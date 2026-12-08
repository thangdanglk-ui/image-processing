import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cnn_model import BrainTumorCNN
from scripts.dataset import (
    BrainMRIDataset,
    collect_mri_samples,
    create_synthetic_dataset,
    split_train_val,
)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(labels: list[int]) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def save_curves(history: dict, out_path: Path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện BrainTumorCNN từ đầu (PyTorch)")
    parser.add_argument("--train_dir", type=str, default="dataset/train")
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--out_dir", type=str, default="models/weights")
    parser.add_argument("--preprocess", action="store_true", help="Bật tiền xử lý (Crop ROI + Median + CLAHE)")
    parser.add_argument("--smoke_test", action="store_true", help="Chạy thử với dữ liệu giả lập")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Thiết bị: {device}")

    train_dir = Path(args.train_dir)
    seen_hashes: set[str] = set()
    if args.smoke_test:
        train_dir = Path("dataset/smoke_test")
        create_synthetic_dataset(train_dir, num_per_class=20, img_size=args.img_size)
    elif Path(args.test_dir).exists():
        # Quét tập Test trước để loại bỏ ảnh trùng/rò rỉ sang Train
        collect_mri_samples(args.test_dir, deduplicate=True, seen_hashes=seen_hashes)

    paths, labels = collect_mri_samples(train_dir, deduplicate=not args.smoke_test, seen_hashes=seen_hashes)
    (x_tr, y_tr), (x_va, y_va) = split_train_val(paths, labels, val_ratio=0.15, seed=42)

    train_ds = BrainMRIDataset(x_tr, y_tr, img_size=args.img_size, augment=True, preprocess=args.preprocess)
    val_ds = BrainMRIDataset(x_va, y_va, img_size=args.img_size, augment=False, preprocess=args.preprocess)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = BrainTumorCNN(in_channels=1, num_classes=2, dropout=0.3).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] BrainTumorCNN tổng tham số: {total_params:,}")

    class_weights = compute_class_weights(y_tr).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_brain_tumor_cnn.pth"

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}"
        )

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "img_size": args.img_size,
                    "preprocess": args.preprocess,
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                },
                best_path,
            )

    with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_curves(history, out_dir / "training_curves.png")
    print(f"[Done] Đã lưu mô hình tốt nhất (Val Acc={best_val_acc:.4f}) tại: {best_path}")


if __name__ == "__main__":
    main()
