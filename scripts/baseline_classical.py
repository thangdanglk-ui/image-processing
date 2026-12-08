import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from scripts.dataset import collect_mri_samples
from scripts.preprocessing import preprocess_mri


def extract_classical_features(paths: list[Path], img_size: int = 128, use_prep: bool = True) -> np.ndarray:
    """
    Trích xuất đặc trưng xử lý ảnh truyền thống (Chương 4 & Chương 5 giáo trình):
    1. Sobel Gradient Orientation Histogram (chia lưới 8x8 ô, mỗi ô 9 hướng) mô tả biên cấu trúc não/khối u
    2. Histogram mức xám chuẩn hóa (32 bins) mô tả phân bố cường độ sáng
    """
    cell_size = img_size // 8
    feats = []
    for p in paths:
        arr = np.array(Image.open(p).convert("L"), dtype=np.uint8)
        if use_prep:
            arr = preprocess_mri(arr)
        arr = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

        gx = cv2.Sobel(arr, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(arr, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0) / 20.0  # 9 bins [0..8]
        bin_idx = np.clip(ang.astype(np.int32), 0, 8)

        hog_vec = np.zeros((8, 8, 9), dtype=np.float32)
        for r in range(8):
            r0, r1 = r * cell_size, (r + 1) * cell_size
            for c in range(8):
                c0, c1 = c * cell_size, (c + 1) * cell_size
                hog_vec[r, c] = np.bincount(bin_idx[r0:r1, c0:c1].ravel(), weights=mag[r0:r1, c0:c1].ravel(), minlength=9)
        hog_flat = hog_vec.ravel()
        hog_flat /= (np.linalg.norm(hog_flat) + 1e-8)

        hist = cv2.calcHist([arr], [0], None, [32], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-8)
        feats.append(np.concatenate([hog_flat, hist]))
    return np.vstack(feats)


def main():
    parser = argparse.ArgumentParser(description="Chạy Baseline truyền thống (HOG + Histogram + SVM)")
    parser.add_argument("--train_dir", type=str, default="dataset/train")
    parser.add_argument("--test_dir", type=str, default="dataset/test")
    parser.add_argument("--out_dir", type=str, default="docs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    x_test, y_test = collect_mri_samples(args.test_dir, deduplicate=True, seen_hashes=seen)
    x_train, y_train = collect_mri_samples(args.train_dir, deduplicate=True, seen_hashes=seen)

    t0 = time.time()
    print("[Baseline] Đang trích xuất đặc trưng HOG + Histogram cho tập Train/Test...")
    f_train = extract_classical_features(x_train, img_size=128, use_prep=True)
    f_test = extract_classical_features(x_test, img_size=128, use_prep=True)
    print(f"[Baseline] Kích thước vector đặc trưng: {f_train.shape[1]} chiều ({time.time() - t0:.1f}s)")

    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=42))
    t1 = time.time()
    clf.fit(f_train, y_train)
    train_sec = time.time() - t1

    preds = clf.predict(f_test)
    probs = clf.predict_proba(f_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)

    print("\n=== KẾT QUẢ BASELINE TRUYỀN THỐNG (HOG + HISTOGRAM + SVM) ===")
    print(f"Train time: {train_sec:.1f}s | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    out_csv = out_dir / "baseline_classical_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "accuracy", "precision", "recall", "f1", "roc_auc", "train_sec"])
        writer.writeheader()
        writer.writerow({
            "model": "Classical Baseline (HOG + Hist + SVM)",
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "train_sec": round(train_sec, 1),
        })
    print(f"[Done] Đã lưu kết quả Baseline tại: {out_csv}")


if __name__ == "__main__":
    main()
