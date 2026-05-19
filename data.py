import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CACHE_PATH = "data/celeba_64.pt"


class CelebADataset(Dataset):
    """Loads CelebA faces from a pre-built tensor cache for zero PIL overhead.

    Build the cache once with: python cache_dataset.py
    Falls back to HuggingFace on-the-fly loading if the cache does not exist.
    """

    def __init__(self, image_size=64, split="train", cache_dir="data"):
        if os.path.exists(CACHE_PATH):
            self.imgs = torch.load(CACHE_PATH, weights_only=True)  # (N, 3, 64, 64) uint8
            self._use_cache = True
        else:
            print(f"cache not found at {CACHE_PATH}, loading from HuggingFace (slow)")
            print("run 'python cache_dataset.py' once to speed up training")
            from datasets import load_dataset
            os.makedirs(cache_dir, exist_ok=True)
            self.ds = load_dataset("nielsr/CelebA-faces", split=split, cache_dir=cache_dir)
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
            ])
            self._use_cache = False

    def __len__(self):
        return len(self.imgs) if self._use_cache else len(self.ds)

    def __getitem__(self, i):
        if self._use_cache:
            return self.imgs[i].float() / 255.0   # (3, 64, 64) float32 in [0, 1]
        img = self.ds[i]["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.transform(img)
