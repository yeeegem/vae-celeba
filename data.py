import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CelebADataset(Dataset):
    """Thin torch wrapper around the HuggingFace CelebA mirror.

    The HuggingFace `datasets` package downloads and caches the images on
    first call. We resize to 64x64 and normalize to [0, 1].
    """

    def __init__(self, image_size=64, split="train", cache_dir="data"):
        from datasets import load_dataset
        os.makedirs(cache_dir, exist_ok=True)
        # nielsr/CelebA-faces is image-only and reliably hosted
        self.ds = load_dataset("nielsr/CelebA-faces", split=split, cache_dir=cache_dir)
        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img = self.ds[i]["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.transform(img)
