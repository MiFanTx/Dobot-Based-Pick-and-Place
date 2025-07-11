import os

import matplotlib
import numpy as np
import torch

from depth_anything_v2.dpt import DepthAnythingV2


class DepthController:
    def __init__(self,
                 encoder: str = 'vitl',
                #  input_size: int = 518,
                 checkpoint_dir: str = 'checkpoints',
                 device: str = None,
                 grayscale: bool = False):
        """
        Wraps Depth Anything V2 for easy inference.
        Args:
          encoder: one of 'vits','vitb','vitl','vitg'
          input_size: input resolution for the model
          checkpoint_dir: where to load checkpoints from
          device: 'cuda'|'mps'|'cpu' (auto-detected if None)
          grayscale: if True, returns a 3-channel gray map
        """
        # choose device
        if device:
            self.device = device
        else:
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'

        # self.input_size = input_size
        self.grayscale = grayscale
        self.cmap = matplotlib.colormaps.get_cmap('Spectral_r')

        # model configuration matches run.py defaults :contentReference[oaicite:4]{index=4}
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536,1536,1536,1536]}
        }

        # instantiate & load weights
        cfg = model_configs[encoder]
        self.model = DepthAnythingV2(**cfg)
        ckpt = os.path.join(checkpoint_dir,
                            f'depth_anything_v2_{encoder}.pth')
        self.model.load_state_dict(torch.load(ckpt,
                                    map_location='cpu'))
        self.model = self.model.to(self.device).eval()

    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """
        Run the model’s infer_image on a single BGR image.
        Returns:
          depth: 2D float32 array (same H×W as input), raw depth values.
        """
        # DepthAnythingV2.infer_image expects a BGR numpy array :contentReference[oaicite:5]{index=5}
        depth = self.model.infer_image(image)
        return depth

    def get_depth_map(self, image: np.ndarray) -> np.ndarray:
        """
        Returns an 8-bit [0–255] depth map.
        """
        depth = self.estimate_depth(image)
        # normalize to 0–255
        norm = (depth - depth.min()) / (depth.max() - depth.min())
        depth_u8 = (norm * 255.0).astype(np.uint8)
        return depth_u8

    def get_color_map(self, image: np.ndarray) -> np.ndarray:
        """
        Returns a BGR colorized depth map.
        If grayscale=True, returns a 3-channel gray map instead.
        """
        depth_u8 = self.get_depth_map(image)
        if self.grayscale:
            # stack to 3 channels
            return np.repeat(depth_u8[:, :, None], 3, axis=2)
        # apply Spectral_r colormap
        norm = depth_u8.astype(np.float32) / 255.0
        colored = (self.cmap(norm)[:, :, :3] * 255).astype(np.uint8)
        # matplotlib gives RGB, convert to BGR
        return colored[:, :, ::-1]
