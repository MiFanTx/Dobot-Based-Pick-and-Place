import sys
import torch

print("📌 Python version:", sys.version.replace("\n", " "))
print("📌 PyTorch version:", torch.__version__)
print("📌 CUDA (torch.version):", torch.version.cuda)
print("📌 CUDA available:", torch.cuda.is_available())
print("📌 CUDA devices count:", torch.cuda.device_count())
if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    print("📌 Current CUDA device idx:", idx)
    print("📌 CUDA device name:", torch.cuda.get_device_name(idx))
