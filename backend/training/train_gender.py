"""
Train the ViT-B/16 gender binary classifier.

Usage:
  python training/train_gender.py --epochs 10 --batch_size 32 --lr 1e-4

Requires dataset at backend/data/gender/ (run download_dataset.py --dataset gender first).
Saves best model to backend/saved_models/gender_classifier.pth
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.dataset import build_dataloaders
from config import config


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(imgs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)

        probs = torch.softmax(logits, dim=1)[:, 1]  # P(Male)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_loss += loss.item() * imgs.size(0)
        total += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return total_loss / total, total_correct / total, all_preds, all_labels, all_probs


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    data_dir = Path(__file__).resolve().parent.parent / "data" / "gender"
    if not data_dir.exists():
        print(f"ERROR: Dataset not found at {data_dir}")
        print("Run: python training/download_dataset.py --dataset gender")
        sys.exit(1)

    train_loader, val_loader, classes = build_dataloaders(
        data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )
    print(f"Classes: {classes}")

    model = timm.create_model(
        "vit_base_patch16_224",
        pretrained=True,
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_acc = 0.0
    save_path = config.GENDER_MODEL_PATH
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10} {'AUC':>8}")
    print("-" * 63)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc, preds, labels, probs = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        try:
            auc = roc_auc_score(labels, probs)
        except Exception:
            auc = float("nan")

        elapsed = time.time() - t0
        print(f"{epoch:>6} {train_loss:>11.4f} {train_acc*100:>9.2f}% "
              f"{val_loss:>10.4f} {val_acc*100:>9.2f}% {auc:>8.4f}  [{elapsed:.1f}s]")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ New best model saved ({val_acc*100:.2f}%)")

    print("\n── Final Validation Report ──────────────────────────────────────")
    model.load_state_dict(torch.load(save_path, map_location=device))
    _, final_acc, preds, labels, _ = evaluate(model, val_loader, criterion, device)
    print(f"Best validation accuracy: {final_acc*100:.2f}%")
    print(classification_report(labels, preds, target_names=classes))
    print(f"\nModel saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ViT gender classifier")
    parser.add_argument("--epochs",      type=int,   default=10)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int,   default=4)
    main(parser.parse_args())
