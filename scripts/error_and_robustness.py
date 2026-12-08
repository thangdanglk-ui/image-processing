import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from models.cnn_model import BrainTumorCNN
from models.gradcam import GradCAM, overlay_gradcam
from scripts.dataset import BrainMRIDataset, collect_mri_samples
from scripts.preprocessing import preprocess_mri


class PerturbedMRIDataset(Dataset):
    """Tập Test có áp dụng nhiễu/mờ/thay đổi độ sáng để kiểm thử độ bền vững (Robustness)."""

    def __init__(self, paths: list[Path], labels: list[int], img_size: int, mode: str, preprocess: bool):
        self.paths = paths
        self.labels = labels
        self.img_size = img_size
        self.mode = mode
        self.preprocess = preprocess
        self.rng = np.random.default_rng(42)

    def __len__(self) -> int:
        return len(self.paths)

    def _perturb(self, arr: np.ndarray) -> np.ndarray:
        if self.mode == "gaussian_noise":
            noise = self.rng.normal(0, 15.0, size=arr.shape)
            return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self.mode == "gaussian_blur":
            return cv2.GaussianBlur(arr, (5, 5), 1.2)
        if self.mode == "gamma_dark":
            return np.clip(((arr.astype(np.float32) / 255.0) ** 1.4) * 255.0, 0, 255).astype(np.uint8)
        if self.mode == "gamma_bright":
            return np.clip(((arr.astype(np.float32) / 255.0) ** 0.7) * 255.0, 0, 255).astype(np.uint8)
        return arr

    def __getitem__(self, idx: int):
        arr = np.array(Image.open(self.paths[idx]).convert("L"), dtype=np.uint8)
        arr = self._perturb(arr)
        if self.preprocess:
            arr = preprocess_mri(arr)
        arr = cv2.resize(arr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(arr).float().unsqueeze(0) / 255.0
        tensor = (tensor - 0.5) / 0.5
        return tensor, torch.tensor(self.labels[idx], dtype=torch.long)


def evaluate_loader(model, loader, device):
    preds, probs, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            p = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            c = torch.argmax(logits, dim=1).cpu().numpy()
            probs.extend(p.tolist())
            preds.extend(c.tolist())
            targets.extend(y.numpy().tolist())
    return {
        "acc": accuracy_score(targets, preds),
        "prec": precision_score(targets, preds, zero_division=0),
        "rec": recall_score(targets, preds, zero_division=0),
        "f1": f1_score(targets, preds, zero_division=0),
        "auc": roc_auc_score(targets, probs),
    }, preds, probs, targets


def save_correct_vs_error(
    model, paths: list[Path], targets: list[int], preds: list[int], probs: list[float],
    img_size: int, use_prep: bool, device, out_path: Path
):
    tp = [i for i, (t, p) in enumerate(zip(targets, preds)) if t == 1 and p == 1][:2]
    tn = [i for i, (t, p) in enumerate(zip(targets, preds)) if t == 0 and p == 0][:2]
    fn = [i for i, (t, p) in enumerate(zip(targets, preds)) if t == 1 and p == 0][:2]
    fp = [i for i, (t, p) in enumerate(zip(targets, preds)) if t == 0 and p == 1][:2]

    cases = [("ĐÚNG (TP)", idx) for idx in tp] + [("ĐÚNG (TN)", idx) for idx in tn] + \
            [("SAI (FN - Bỏ sót u)", idx) for idx in fn] + [("SAI (FP)", idx) for idx in fp]

    if not cases:
        return

    gradcam = GradCAM(model, model.stage4)
    fig, axes = plt.subplots(len(cases), 2, figsize=(7.5, 2.8 * len(cases)))
    if len(cases) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (tag, idx) in enumerate(cases):
        arr = np.array(Image.open(paths[idx]).convert("L"), dtype=np.uint8)
        if use_prep:
            arr = preprocess_mri(arr)
        gray = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        t = ((torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 255.0) - 0.5) / 0.5
        cam, pred_c, conf = gradcam.generate(t.to(device))
        overlay = overlay_gradcam(gray, cam, alpha=0.45)

        true_lbl = "yes" if targets[idx] == 1 else "no"
        pred_lbl = "yes" if pred_c == 1 else "no"
        axes[row, 0].imshow(gray, cmap="gray")
        axes[row, 0].set_title(f"{tag} | Thực tế: {true_lbl}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title(f"Grad-CAM | Dự đoán: {pred_lbl} ({conf*100:.1f}%)", fontsize=9)
        axes[row, 1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Phân tích ca Đúng/Sai & Kiểm thử độ bền vững")
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--weights", type=str, default="models/weights/best_brain_tumor_cnn.pth")
    parser.add_argument("--out_dir", type=str, default="docs")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    img_size = int(ckpt.get("img_size", 224))
    use_prep = bool(ckpt.get("preprocess", False))

    model = BrainTumorCNN(in_channels=1, num_classes=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_test, y_test = collect_mri_samples(args.test_dir, deduplicate=True)

    # 1. Đánh giá chuẩn & xuất ca Đúng/Sai
    clean_ds = BrainMRIDataset(x_test, y_test, img_size=img_size, augment=False, preprocess=use_prep)
    clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    clean_metrics, preds, probs, targets = evaluate_loader(model, clean_loader, device)
    save_correct_vs_error(
        model, x_test, targets, preds, probs, img_size, use_prep, device, out_dir / "correct_vs_error_cases.png"
    )

    # 2. Kiểm thử độ bền vững dưới nhiễu / mờ / đổi sáng
    scenarios = [
        ("clean", "Ảnh gốc (Clean)"),
        ("gaussian_noise", "Nhiễu Gaussian (sigma=15)"),
        ("gaussian_blur", "Làm mờ (Gaussian Blur 5x5)"),
        ("gamma_dark", "Giảm sáng (Gamma=1.4)"),
        ("gamma_bright", "Tăng sáng (Gamma=0.7)"),
    ]
    rows = []
    for mode, desc in scenarios:
        if mode == "clean":
            m = clean_metrics
        else:
            ds = PerturbedMRIDataset(x_test, y_test, img_size, mode, use_prep)
            ld = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            m, _, _, _ = evaluate_loader(model, ld, device)
        row = {"scenario": desc, **{k: round(v, 4) for k, v in m.items()}}
        rows.append(row)
        print(f"[Robustness] {desc:<28} | Acc={m['acc']:.4f} | F1={m['f1']:.4f} | AUC={m['auc']:.4f}")

    with (out_dir / "robustness_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    names = [r["scenario"] for r in rows]
    accs = [r["acc"] * 100 for r in rows]
    aucs = [r["auc"] * 100 for r in rows]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#2563eb")
    ax.bar(x + w / 2, aucs, w, label="ROC-AUC (%)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(50, 102)
    ax.set_title("Độ bền vững của BrainTumorCNN dưới các điều kiện suy giảm ảnh")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_chart.png", dpi=150)
    plt.close(fig)
    print(f"[Done] Đã lưu phân tích đúng/sai & độ bền vững tại: {out_dir}")


if __name__ == "__main__":
    main()
