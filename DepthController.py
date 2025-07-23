from __future__ import annotations

"""DepthController — robust, memory‑aware wrapper for Depth‑Anything V2
-----------------------------------------------------------------------
* Works on 8 GB GPUs (defaults: ViT‑B backbone + FP16 weights).
* Supports **metric** (metre‑scaled) and **relative** checkpoints.
* Handles ImageNet normalisation, padding to 14‑pixel patch size, AMP,
  optional down‑scaling, and CUDA fragmentation fixes.

Public API
~~~~~~~~~~
    estimate_depth(bgr)  → H×W float32 depth (metres or relative)
    get_depth_map(bgr)   → H×W uint8  (grayscale for display)
    get_color_map(bgr)   → H×W×3 uint8 (Spectral_r colormap)

Example
~~~~~~~
```python
model = DepthController(model_type='metric', encoder='vitb',
                        precision='fp16', resize_max_edge=640,
                        invert_near=True)
meters = model.estimate_depth(frame_bgr)
vis    = model.get_color_map(frame_bgr)
```
"""

import os
from typing import Literal, Optional, Tuple

# --------------------------- env: reduce fragmentation --------------------------
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import cv2
import numpy as np
import torch
from torch.cuda.amp import autocast
import matplotlib

from depth_anything_v2.dpt import DepthAnythingV2

__all__ = ["DepthController"]
PATCH = 14  # DINOv2 ViT‑/14 patch size


class DepthController:
    """Depth‑Anything V2 controller that runs on limited VRAM."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        *,
        encoder: Literal["vits", "vitb", "vitl", "vitg"] = "vitb",
        model_type: Literal["metric", "relative"] = "metric",
        dataset: Literal["hypersim", "vkitti"] = "hypersim",
        max_depth: int = 20,
        precision: Literal["auto", "fp16", "fp32"] = "auto",
        resize_max_edge: Optional[int] = None,
        checkpoint_dir: str = "checkpoints",
        device: Optional[str] = None,
        grayscale: bool = False,
        invert_near: bool = False,
    ) -> None:
        # ---------------- device ----------------
        if device:
            self.device = torch.device(device)
        else:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")

        # --------------- precision --------------
        if precision == "auto":
            self.precision = "fp16" if self.device.type == "cuda" else "fp32"
        else:
            self.precision = precision

        # --------------- flags ------------------
        self.metric_model = model_type == "metric"
        self.grayscale = grayscale
        self.invert_near = invert_near
        self.max_depth = max_depth
        self.resize_max_edge = resize_max_edge

        # --------------- backbone cfg -----------
        cfgs = {
            "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
        }
        model_cfg = cfgs[encoder].copy()
        if self.metric_model:
            model_cfg["max_depth"] = max_depth

        # --------------- build model ------------
        try:
            self.model = DepthAnythingV2(**model_cfg).to(self.device)
        except TypeError:
            model_cfg.pop("max_depth", None)
            self.model = DepthAnythingV2(**model_cfg).to(self.device)

        # --------------- load checkpoint --------
        ckpt = (
            f"depth_anything_v2_metric_{dataset}_{encoder}.pth" if self.metric_model
            else f"depth_anything_v2_{encoder}.pth"
        )
        path = os.path.join(checkpoint_dir, ckpt)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        self.model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        self.model.eval()
        torch.set_grad_enabled(False)

        # --------------- precision tweaks -------
        self._supports_infer = self.metric_model and hasattr(self.model, "infer_image")

        if self.precision == "fp16" and self.device.type == "cuda" and not self._supports_infer:
            # Safe to convert weights to half only when we control the input dtype.
            self.model.half()
            self.use_amp = False  # activations already half
        else:
            # Keep FP32 weights; optional AMP for memory during activations.
            self.use_amp = self.device.type == "cuda" and self.precision != "fp16"

# --------------- colormap --------------- ---------------
        self._cmap = matplotlib.colormaps.get_cmap("Spectral_r")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _downscale(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.resize_max_edge is None:
            return img, 1.0
        h, w = img.shape[:2]
        long_edge = max(h, w)
        if long_edge <= self.resize_max_edge:
            return img, 1.0
        scale = self.resize_max_edge / long_edge
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

    def _pad(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        h, w = img.shape[:2]
        pad_h, pad_w = (-h) % PATCH, (-w) % PATCH
        if pad_h == 0 and pad_w == 0:
            return img, (h, w)
        padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        return padded, (h, w)

    def _prepare(self, bgr: np.ndarray):
        bgr_ds, scale = self._downscale(bgr)
        bgr_pad, orig_hw = self._pad(bgr_ds)
        rgb = cv2.cvtColor(bgr_pad, cv2.COLOR_BGR2RGB)
        arr = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=arr.dtype).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], dtype=arr.dtype).view(3, 1, 1)
        arr = (arr - mean) / std
        if self.precision == "fp16" and self.device.type == "cuda":
            arr = arr.half()
        return arr.unsqueeze(0).to(self.device), orig_hw, scale

    @staticmethod
    def _crop(tensor, hw):
        H, W = hw
        return tensor[..., :H, :W]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def estimate_depth(self, bgr: np.ndarray) -> np.ndarray:
        """Return depth map as float32.

        * Metric model: tries `.infer_image` wrapper (handles its own
          pre‑processing); falls back to tensor path if unavailable.
        * Relative model: always uses tensor path.
        """
        # ---------- metric fast path using model's built‑in helper ----------
        if self.metric_model:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            if not hasattr(self, "_hf_proc"):
                CKPT = ("depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf")
                self._hf_proc  = AutoImageProcessor.from_pretrained(CKPT)
                self._hf_model = AutoModelForDepthEstimation.from_pretrained(
                    CKPT, torch_dtype="auto",
                    device_map={"": self.device.type}
                ).to(self.device)
            inputs = self._hf_proc(images=bgr, return_tensors="pt").to(self.device)
            with torch.no_grad():
                depth = self._hf_model(**inputs).predicted_depth.squeeze().cpu().numpy()
            return depth.astype(np.float32)  # metres

        # ---------- generic tensor path (relative or fallback) --------------
        tensor, hw, scale = self._prepare(bgr)
        with autocast(enabled=self.use_amp):
            pred = self.model(tensor)
        depth_pred = pred[0, 0] if pred.dim() == 4 else pred[0]
        depth = self._crop(depth_pred, hw).cpu().float().numpy()
        if scale != 1.0:
            depth = cv2.resize(depth, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC) / scale
        del pred, depth_pred, tensor
        torch.cuda.empty_cache()
        return depth.astype(np.float32)

    def get_depth_map(self, bgr: np.ndarray) -> np.ndarray:
        d = self.estimate_depth(bgr)
        if self.metric_model:
            # Adaptive normalisation: 2–98 percentile, then stretch to 0‑255
            valid = d > 0
            if np.any(valid):
                vmin, vmax = np.percentile(d[valid], (2, 98))
                if vmax - vmin < 1e-6:          # flat scene guard
                    vmin, vmax = 0.0, self.max_depth
            else:
                vmin, vmax = 0.0, self.max_depth
            d_clip = np.clip(d, vmin, vmax)
            d_u8 = cv2.normalize(d_clip, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            d_min, d_max = d.min(), d.max()
            if d_max - d_min < 1e-6:
                d_u8 = np.zeros_like(d, dtype=np.uint8)
            else:
                d_u8 = cv2.convertScaleAbs(d - d_min, alpha=255.0 / (d_max - d_min))
        if self.invert_near:
            d_u8 = cv2.bitwise_not(d_u8)
        return d_u8

    def get_color_map(self, bgr: np.ndarray) -> np.ndarray:
        gray = self.get_depth_map(bgr)
        if self.grayscale:
            return np.repeat(gray[..., None], 3, axis=2)
        norm = gray.astype(np.float32) / 255.0
        rgb = (self._cmap(norm)[..., :3] * 255.0).astype(np.uint8)
        return rgb[:, :, ::-1]  # RGB → BGR
