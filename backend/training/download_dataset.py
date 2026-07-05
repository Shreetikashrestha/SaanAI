"""
Download and prepare training datasets.

Face Shape Dataset: kaggle datasets download -d niten19/face-shape-dataset
Gender Dataset: Built from UTKFace (kaggle: jangedoo/utkface-new)

Usage:
  python training/download_dataset.py --dataset face_shape
  python training/download_dataset.py --dataset gender
  python training/download_dataset.py --dataset all
"""

import argparse
import os
import shutil
import zipfile
import random
from pathlib import Path
from PIL import Image
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FACE_SHAPE_DIR = DATA_DIR / "face_shape"
GENDER_DIR = DATA_DIR / "gender"


def check_kaggle():
    try:
        import kaggle  # noqa
        return True
    except ImportError:
        print("ERROR: kaggle package not installed. Run: pip install kaggle")
        return False
    except Exception as e:
        print(f"ERROR: Kaggle not configured: {e}")
        print("Create ~/.kaggle/kaggle.json with your API credentials.")
        print("Instructions: https://www.kaggle.com/docs/api")
        return False


def download_face_shape():
    if not check_kaggle():
        return

    print("Downloading face shape dataset from Kaggle …")
    import kaggle
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kaggle.api.dataset_download_files(
        "niten19/face-shape-dataset",
        path=str(DATA_DIR / "face_shape_raw"),
        unzip=True,
    )
    print("Download complete. Organising into train/val splits …")
    _organise_face_shape()


def _organise_face_shape():
    raw_dir = DATA_DIR / "face_shape_raw"
    classes = ["Heart", "Oblong", "Oval", "Round", "Square"]

    # The Kaggle dataset has images in: face-shape-dataset/{class}/{class}*.jpg
    # or sometimes in subdirectories — we handle both structures
    for split in ["train", "val"]:
        for cls in classes:
            (FACE_SHAPE_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    for cls in classes:
        # Try to find images under various path conventions
        candidates = list(raw_dir.rglob(f"*{cls}*/*.jpg")) + \
                     list(raw_dir.rglob(f"*{cls}*/*.jpeg")) + \
                     list(raw_dir.rglob(f"*{cls}*/*.png"))

        # Fallback: look for images in directory named after the class
        if not candidates:
            for d in raw_dir.rglob(cls):
                if d.is_dir():
                    candidates += list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png"))

        if not candidates:
            print(f"  WARNING: No images found for class '{cls}'")
            continue

        random.shuffle(candidates)
        split_idx = int(len(candidates) * 0.85)
        train_imgs = candidates[:split_idx]
        val_imgs   = candidates[split_idx:]

        for imgs, split in [(train_imgs, "train"), (val_imgs, "val")]:
            for i, src in enumerate(imgs):
                dst = FACE_SHAPE_DIR / split / cls / f"{cls}_{i:04d}{src.suffix}"
                shutil.copy2(src, dst)

        print(f"  {cls}: {len(train_imgs)} train, {len(val_imgs)} val")

    print(f"Face shape dataset ready at: {FACE_SHAPE_DIR}")


def download_gender():
    if not check_kaggle():
        return

    print("Downloading UTKFace dataset from Kaggle …")
    import kaggle
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    kaggle.api.dataset_download_files(
        "jangedoo/utkface-new",
        path=str(DATA_DIR / "utkface_raw"),
        unzip=True,
    )
    print("Download complete. Organising gender dataset …")
    _organise_gender()


def _organise_gender():
    """
    UTKFace filename format: [age]_[gender]_[race]_[date&time].jpg
    gender: 0=Male, 1=Female
    """
    raw_dir = DATA_DIR / "utkface_raw"
    gender_map = {"0": "Male", "1": "Female"}
    random.seed(42)

    for split in ["train", "val"]:
        for cls in ["Female", "Male"]:
            (GENDER_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    all_imgs = list(raw_dir.rglob("*.jpg")) + list(raw_dir.rglob("*.png"))
    print(f"  Found {len(all_imgs)} total UTKFace images")

    # Keep 5000 per class for balance
    by_class: dict[str, list[Path]] = {"Female": [], "Male": []}
    for img_path in all_imgs:
        parts = img_path.stem.split("_")
        if len(parts) < 2:
            continue
        gender_code = parts[1]
        if gender_code not in gender_map:
            continue
        by_class[gender_map[gender_code]].append(img_path)

    max_per_class = 5000
    for cls, imgs in by_class.items():
        random.shuffle(imgs)
        imgs = imgs[:max_per_class]
        split_idx = int(len(imgs) * 0.85)
        for i, src in enumerate(imgs[:split_idx]):
            dst = GENDER_DIR / "train" / cls / f"{cls}_{i:04d}{src.suffix}"
            shutil.copy2(src, dst)
        for i, src in enumerate(imgs[split_idx:]):
            dst = GENDER_DIR / "val" / cls / f"{cls}_{i:04d}{src.suffix}"
            shutil.copy2(src, dst)
        print(f"  {cls}: {split_idx} train, {len(imgs)-split_idx} val")

    print(f"Gender dataset ready at: {GENDER_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["face_shape", "gender", "all"], default="all")
    args = parser.parse_args()

    if args.dataset in ("face_shape", "all"):
        download_face_shape()
    if args.dataset in ("gender", "all"):
        download_gender()
