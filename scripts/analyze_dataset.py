import argparse
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.dataset import collect_mri_samples
from scripts.preprocessing import apply_clahe, apply_median_filter, crop_brain_roi


def inspect_split(paths: list[Path]):
    widths, heights, exts, modes = [], [], Counter(), Counter()
    for p in paths:
        exts[p.suffix.lower()] += 1
        with Image.open(p) as im:
            w, h = im.size
            widths.append(w)
            heights.append(h)
            modes[im.mode] += 1
    return {
        "count": len(paths),
        "w_min": min(widths),
        "w_max": max(widths),
        "w_mean": float(np.mean(widths)),
        "h_min": min(heights),
        "h_max": max(heights),
        "h_mean": float(np.mean(heights)),
        "exts": dict(exts),
        "modes": dict(modes),
    }


def save_class_distribution(y_train: list[int], y_test: list[int], out_path: Path):
    labels = ["Không u (no)", "Có u (yes)"]
    tr_counts = [y_train.count(0), y_train.count(1)]
    te_counts = [y_test.count(0), y_test.count(1)]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    b1 = ax.bar(x - width / 2, tr_counts, width, label="Train + Val (sau lọc MD5)", color="#3b82f6")
    b2 = ax.bar(x + width / 2, te_counts, width, label="Test độc lập (sau lọc MD5)", color="#f97316")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title("Phân bố lớp dữ liệu Brain Tumor MRI")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 30, str(int(h)), ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_preprocessing_demo(sample_no: Path, sample_yes: Path, out_path: Path):
    samples = [("Không u (no)", sample_no), ("Có khối u (yes)", sample_yes)]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    titles = ["1. Ảnh gốc", "2. Cắt ROI não (Otsu)", "3. Lọc Trung vị 3×3", "4. Cân bằng CLAHE"]

    for row, (cls_label, path) in enumerate(samples):
        raw = np.array(Image.open(path).convert("L"), dtype=np.uint8)
        roi = crop_brain_roi(raw)
        med = apply_median_filter(roi, ksize=3)
        clahe = apply_clahe(med, clip_limit=2.0, tile_grid_size=(8, 8))
        imgs = [raw, roi, med, clahe]

        for col, im in enumerate(imgs):
            axes[row, col].imshow(cv2.resize(im, (224, 224)), cmap="gray")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10)
            if col == 0:
                axes[row, col].set_ylabel(cls_label, fontsize=10)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Thống kê chi tiết Dataset & Minh họa tiền xử lý")
    parser.add_argument("--train_dir", type=str, default="dataset/train")
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--out_dir", type=str, default="docs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    x_test, y_test = collect_mri_samples(args.test_dir, deduplicate=True, seen_hashes=seen)
    x_train, y_train = collect_mri_samples(args.train_dir, deduplicate=True, seen_hashes=seen)

    st_train = inspect_split(x_train)
    st_test = inspect_split(x_test)

    lines = [
        "=== THỐNG KÊ CHI TIẾT BỘ DỮ LIỆU BRAIN TUMOR MRI ===",
        f"Tổng ảnh hợp lệ (sau lọc trùng MD5): {st_train['count'] + st_test['count']}",
        "",
        f"[Tập Train + Val] Số lượng: {st_train['count']} (no={y_train.count(0)}, yes={y_train.count(1)})",
        f"  - Width : min={st_train['w_min']}, max={st_train['w_max']}, mean={st_train['w_mean']:.1f} px",
        f"  - Height: min={st_train['h_min']}, max={st_train['h_max']}, mean={st_train['h_mean']:.1f} px",
        f"  - Định dạng: {st_train['exts']} | Kênh màu gốc: {st_train['modes']}",
        "",
        f"[Tập Test độc lập] Số lượng: {st_test['count']} (no={y_test.count(0)}, yes={y_test.count(1)})",
        f"  - Width : min={st_test['w_min']}, max={st_test['w_max']}, mean={st_test['w_mean']:.1f} px",
        f"  - Height: min={st_test['h_min']}, max={st_test['h_max']}, mean={st_test['h_mean']:.1f} px",
        f"  - Định dạng: {st_test['exts']} | Kênh màu gốc: {st_test['modes']}",
    ]
    report = "\n".join(lines)
    print(report)
    (out_dir / "dataset_stats.txt").write_text(report, encoding="utf-8")

    save_class_distribution(y_train, y_test, out_dir / "class_distribution.png")
    sample_no = x_test[y_test.index(0)]
    sample_yes = x_test[y_test.index(1)]
    save_preprocessing_demo(sample_no, sample_yes, out_dir / "preprocessing_steps.png")
    print(f"[Done] Đã lưu thống kê và hình minh họa tại: {out_dir}")


if __name__ == "__main__":
    main()
