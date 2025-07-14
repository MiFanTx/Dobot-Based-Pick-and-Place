from timeit import default_timer as timer  # high-res timer

import cv2
import matplotlib.pyplot as plt
import torch
from depth_anything_v2.dpt import DepthAnythingV2

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}

encoder = 'vitl' # or 'vits', 'vitb', 'vitg'

model = DepthAnythingV2(**model_configs[encoder])
model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{encoder}.pth', map_location='cpu'))
model = model.to(DEVICE).eval()

raw_img = cv2.imread('assets/test_indoor_ball.jpg') # HxWxC BGR image

# Start timing
start = timer()
depth = model.infer_image(raw_img) # HxW raw depth map in numpy

end = timer()
elapsed = end - start

print(elapsed)

plt.imshow(depth, cmap='plasma')
plt.colorbar(label='Depth')
plt.title('Predicted Depth Map')
plt.axis('off')
plt.show()