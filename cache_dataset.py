"""Run once to build data/celeba_64.pt.

Loads all CelebA images via HuggingFace, resizes to 64x64, and saves as a
single uint8 tensor of shape (N, 3, 64, 64). Training then reads straight
from memory with no PIL overhead.

Usage: python cache_dataset.py
"""
import os
import torch
from torchvision import transforms
from datasets import load_dataset
from tqdm import tqdm

IMAGE_SIZE = 64
OUT_PATH = "data/celeba_64.pt"

os.makedirs("data", exist_ok=True)

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),   # -> float32 in [0, 1]
])

print("loading CelebA from HuggingFace...")
ds = load_dataset("nielsr/CelebA-faces", split="train", cache_dir="data")
print(f"{len(ds)} images, converting to tensors...")

imgs = []
for item in tqdm(ds):
    img = item["image"]
    if img.mode != "RGB":
        img = img.convert("RGB")
    t = transform(img)                         # (3, 64, 64) float32
    imgs.append((t * 255).byte())              # store as uint8 to save RAM

data = torch.stack(imgs)                       # (N, 3, 64, 64) uint8
print(f"tensor shape: {data.shape}, size: {data.nbytes / 1e9:.2f} GB")
torch.save(data, OUT_PATH)
print(f"saved to {OUT_PATH}")
