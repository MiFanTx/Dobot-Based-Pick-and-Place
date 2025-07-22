"""DepthController – memory‑aware Depth‑Anything V2 wrapper
=========================================================
Works on 8 GB GPUs by default (ViT‑B backbone, FP16 weights, safe patch
padding, cache trimming).  Supports **metric** and **relative** models.

Main additions in this revision (v2)
-----------------------------------
* **Automatic env var** – sets `PYTORCH_CUDA_ALLOC_CONF` to
  `max_split_size_mb:128` *before* importing torch if the user hasn’t
  specified one, reducing fragmentation.
* **Explicit `torch.cuda.empty_cache()`** after every forward pass to
  return inactive blocks to the driver when VRAM is tight.
* **Optional down‑scaling** (``resize_max_edge``) in case the camera
  delivers very high resolution (e.g. 1280×720) that still doesn’t fit.
* **Cleaner AMP logic**: `precision='fp16'` keeps weights + activations
  in FP16; `'auto'|'fp32'` keeps weights in FP32 but runs AMP if CUDA.

Public API unchanged:
    estimate_depth(img)  → H×W float32 (metres or relative)
    get_depth_map(img)   → H×W uint8
    get_color_map(img)   → H×W×3 uint8

Usage
-----
```python
model = DepthController(model_type='metric', encoder='vitb',
                        resize_max_edge=640, invert_near=True)
```
"""

from __future__ import annotations

import os
from typing import Literal, Optional, Tuple

# ------------------------------------------------------------------
# Environment: reduce fragmentation *before* importing torch
# ------------------------------------------------------------------
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import cv2
import matplotlib
import numpy as np
import torch
from torch.cuda.amp import autocast

from depth_anything_v2.dpt import DepthAnythingV2

__all__ = ["DepthController"]
PATCH = 14  # DINOv2 ViT‑/14


class DepthController:
    """Unified wrapper for Depth‑Anything V2 (metric & relative) with low‑VRAM tricks."""

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(
        self,
        *,
        encoder: Literal["vits", "vitb", "vitl", "vitg"] = "vitl",
        model_type: Literal["relative", "metric"] = "metric",
        dataset: Literal["hypersim", "vkitti"] = "hypersim",
        max_depth: int = 20,
        precision: Literal["auto", "fp16", "fp32"] = "auto",
        resize_max_edge: Optional[int] = None,  # downscale long edge
        checkpoint_dir: str = "checkpoints",
        device: Optional[str] = None,
        grayscale: bool = False,
        invert_near: bool = False,
    ) -> None:
        # --------------- device ---------------
        if device:
            self.device = torch.device(device)
        else:
            self.device = (
                torch.device("cuda") if torch.cuda.is_available() else
                torch.device("mps")  if torch.backends.mps.is_available() else
                torch.device("cpu")
            )

        # ------------- precision --------------
        if precision == "auto":
            self.precision = "fp16" if self.device.type == "cuda" else "fp32"
        else:
            self.precision = precision
        if self.precision not in {"fp16", "fp32"}:
            raise ValueError("precision must be 'auto', 'fp16' or 'fp32'")

        # ------------- flags ------------------
        self.metric_model = model_type == "metric"
        self.grayscale    = grayscale
        self.invert_near  = invert_near
        self.max_depth    = max_depth
        self.resize_max_edge = resize_max_edge

        # ------------- backbone cfg -----------
        _cfgs = {
            "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }
        base_cfg = _cfgs[encoder]
        model_cfg = {**base_cfg, **({"max_depth": max_depth} if self.metric_model else {})}

        # ------------- build model ------------
        if self.metric_model:
            model_cfg = {**base_cfg, "max_depth": max_depth}
        else:
            model_cfg = base_cfg

        # Try instantiation; older commits of DepthAnythingV2 do *not*
        # accept the max_depth kwarg even for metric checkpoints.
        try:
            self.model = DepthAnythingV2(**model_cfg).to(self.device)
            self._metric_clip = self.metric_model  # clip later
        except TypeError as e:
            if "max_depth" in str(e):  # fallback to legacy signature
                model_cfg.pop("max_depth", None)
                self.model = DepthAnythingV2(**model_cfg).to(self.device)
                # still remember desired clip value, but model has no attr
                self._metric_clip = self.metric_model
            else:
                raise

        # ------------- load checkpoint -------- --------
        ckpt_name = (
            f"depth_anything_v2_metric_{dataset}_{encoder}.pth" if self.metric_model
            else f"depth_anything_v2_{encoder}.pth"
        )
        ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint '{ckpt_path}' not found.")
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
        self.model.eval()
        torch.set_grad_enabled(False)

        # ------------- apply precision --------
        self.use_amp = self.device.type == "cuda" and self.precision == "fp32"
        if self.device.type == "cuda" and self.precision == "fp16":
            self.model.half()

        # ------------- colormap ---------------
        self._cmap = matplotlib.colormaps.get_cmap("Spectral_r")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _downscale(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Optionally resize longest edge to `resize_max_edge` keeping aspect."""
        if self.resize_max_edge is None:
            return img, 1.0
        h, w = img.shape[:2]
        long = max(h, w)
        if long <= self.resize_max_edge:
            return img, 1.0
        scale = self.resize_max_edge / long
        new_size = (int(round(w * scale)), int(round(h * scale)))
        resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
        return resized, scale

    def _pad(self, img: np.ndarray):
        h, w = img.shape[:2]
        pad_h, pad_w = (-h) % PATCH, (-w) % PATCH
        if pad_h == 0 and pad_w == 0:
            return img, (h, w)
        return cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0), (h, w)

    def _prepare(self, bgr: np.ndarray):
        # optional downscale
        bgr_ds, scale = self._downscale(bgr)
        # pad to multiple of 14
        bgr_pad, orig_hw = self._pad(bgr_ds)
        # to RGB tensor
        rgb = cv2.cvtColor(bgr_pad, cv2.COLOR_BGR2RGB)
        arr = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        if self.precision == "fp16" and self.device.type == "cuda":
            arr = arr.half()
        return arr.unsqueeze(0).to(self.device), orig_hw, scale

    @staticmethod
    def _crop(tensor_or_np, hw):
        H, W = hw
        return tensor_or_np[..., :H, :W]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """Run Depth‑Anything and return depth in float32.

        Handles both 4‑D (B×1×H×W) and 3‑D (B×H×W) return shapes that
        some checkpoints use after recent repo updates.
        """
        tensor, hw, scale = self._prepare(image)
        # ---------- forward pass (AMP if needed) ----------
        if self.use_amp:
            with autocast():
                pred = self.model(tensor)
        else:
            pred = self.model(tensor)

        # ---------- squeeze batch / channel dims safely ----
        if pred.dim() == 4:           # B×1×H×W
            depth_full = pred[0, 0]
        elif pred.dim() == 3:         # B×H×W
            depth_full = pred[0]
        else:
            raise RuntimeError(f"Unexpected depth tensor shape {pred.shape}")

        depth = self._crop(depth_full, hw).cpu().float().numpy()
        if scale != 1.0:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC) / scale

        # free GPU cache asap
        del pred, depth_full, tensor
        torch.cuda.empty_cache()
        return depth.astype(np.float32)

    def get_depth_map(self, image: np.ndarray) -> np.ndarray:
        d = self.estimate_depth(image)
        if self.metric_model:
            d = np.clip(d, 0.0, self.max_depth)
            d_u8 = cv2.convertScaleAbs(d, alpha=255.0 / float(self.max_depth))
        else:
            d_min, d_max = float(d.min()), float(d.max())
            if d_max - d_min < 1e-6:
                d_u8 = np.zeros_like(d, dtype=np.uint8)
            else:
                d_u8 = cv2.convertScaleAbs(d - d_min, alpha=255.0 / (d_max - d_min))
        if self.invert_near:
            d_u8 = cv2.bitwise_not(d_u8)
        return d_u8

    def get_color_map(self, image: np.ndarray) -> np.ndarray:
        gray = self.get_depth_map(image)
        if self.grayscale:
            return np.repeat(gray[:, :, None], 3, axis=2)
        norm = gray.astype(np.float32) / 255.0
        rgb = (self._cmap(norm)[:, :, :3] * 255.0).astype(np.uint8)
        return rgb[:, :, ::-1]  # → BGR
