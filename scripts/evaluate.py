import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from models.cnn_model import BrainTumorCNN, PlainCNN
from scripts.dataset import BrainMRIDataset, CLASS_NAMES, collect_mri_samples


def _build_model(model_choice: str, state_dict: dict) -> torch.nn.Module:
    if model_choice == "brain_tumor_cnn":
        return BrainTumorCNN(in_channels=1, num_classes=2)
    if model_choice == "plain_cnn":
        return PlainCNN(in_channels=1, num_classes=2)

    keys = set(state_dict.keys())
    has_se_or_shortcut = any(".se." in k or ".shortcut." in k for k in keys)
    if has_se_or_shortcut:
        return BrainTumorCNN(in_channels=1, num_classes=2)
    if keys == set(PlainCNN(in_channels=1, num_classes=2).state_dict().keys()):
        return PlainCNN(in_channels=1, num_classes=2)
    raise ValueError("Không thể tự nhận diện kiến trúc từ state_dict. Vui lòng truyền --model tường minh.")


def save_confusion_matrix(cm: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(["Không u (no)", "Có u (yes)"])
    ax.set_yticklabels(["Không u (no)", "Có u (yes)"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Ma trận nhầm lẫn (Confusion Matrix)")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình CNN trên tập Test độc lập")
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--weights", type=str, default="models/weights/best_brain_tumor_cnn.pth")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "brain_tumor_cnn", "plain_cnn"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--preprocess",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt tiền xử lý (--preprocess / --no-preprocess). Mặc định đọc từ checkpoint.",
    )
    parser.add_argument("--out_cm", type=str, default=None, help="Đường dẫn lưu Confusion Matrix (tùy chọn)")
    parser.add_argument("--no_dedup", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    img_size = int(ckpt.get("img_size", 224))
    use_preprocess = bool(ckpt.get("preprocess", False)) if args.preprocess is None else args.preprocess

    x_test, y_test = collect_mri_samples(args.test_dir, deduplicate=not args.no_dedup)

    test_ds = BrainMRIDataset(x_test, y_test, img_size=img_size, augment=False, preprocess=use_preprocess)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    state_dict = ckpt["model_state_dict"]
    model = _build_model(args.model, state_dict).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    all_preds, all_probs, all_targets = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            logits = model(x.to(device))
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_targets.extend(y.numpy().tolist())

    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, zero_division=0)
    rec = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    auc = roc_auc_score(all_targets, all_probs) if len(set(all_targets)) > 1 else 0.0

    print("\n=== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}\n")
    print(classification_report(all_targets, all_preds, target_names=CLASS_NAMES, zero_division=0))

    cm = confusion_matrix(all_targets, all_preds)
    weights_path = Path(args.weights)
    out_cm = Path(args.out_cm) if args.out_cm else weights_path.parent / f"confusion_matrix_{weights_path.stem}.png"
    out_cm.parent.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(cm, out_cm)
    print(f"[Done] Đã lưu Confusion Matrix tại: {out_cm}")


if __name__ == "__main__":
    main()
