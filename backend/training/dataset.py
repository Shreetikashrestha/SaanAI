"""
Dataset utilities for training the face shape and gender classifiers.

Face Shape Dataset (Kaggle: niten19/face-shape-dataset):
  data/face_shape/
    ├── train/ {Heart, Oblong, Oval, Round, Square}/
    └── val/   {Heart, Oblong, Oval, Round, Square}/

Gender Dataset (UTKFace subset or CelebA):
  data/gender/
    ├── train/ {Female, Male}/
    └── val/   {Female, Male}/
"""

from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
import numpy as np
from PIL import Image
from collections import Counter


# ── Augmentation transforms ────────────────────────────────────────────────────

def get_train_transforms(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1),
    ])


def get_val_transforms(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── ImageFolder wrapper with class-balanced sampling ──────────────────────────

def build_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """
    Args:
        data_dir: root with train/ and val/ subdirectories.
    Returns:
        (train_loader, val_loader, class_names)
    """
    data_dir = Path(data_dir)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=get_train_transforms(img_size))
    val_ds   = datasets.ImageFolder(data_dir / "val",   transform=get_val_transforms(img_size))

    # Class-balanced sampler to handle imbalanced datasets
    targets = [s[1] for s in train_ds.samples]
    counts = Counter(targets)
    weights = [1.0 / counts[t] for t in targets]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, train_ds.classes


class FaceDataset(Dataset):
    """Generic single-directory face dataset for custom splits."""

    def __init__(self, root: str | Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.classes: list[str] = sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for cls in self.classes:
            for img_path in (self.root / cls).iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
