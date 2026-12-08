import hashlib
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from scripts.preprocessing import preprocess_mri

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["no", "yes"]  # 0: Không có u, 1: Có khối u


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_mri_samples(
    data_dir: str | Path,
    deduplicate: bool = True,
    seen_hashes: set[str] | None = None,
) -> tuple[list[Path], list[int]]:
    """
    Quét thư mục data_dir chứa 2 thư mục con: 'no' (nhãn 0) và 'yes' (nhãn 1).
    Hỗ trợ truyền seen_hashes để lọc trùng MD5 xuyên suốt giữa tập Test và Train.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")

    paths: list[Path] = []
    labels: list[int] = []
    if seen_hashes is None:
        seen_hashes = set()
    duplicates = 0

    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = root / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Thiếu thư mục lớp '{cls_name}' tại: {cls_dir}")

        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                if deduplicate:
                    digest = _file_md5(p)
                    if digest in seen_hashes:
                        duplicates += 1
                        continue
                    seen_hashes.add(digest)
                paths.append(p)
                labels.append(label_idx)

    if not paths:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong {root}")

    if deduplicate and duplicates > 0:
        print(f"[Dataset:{root.name}] Đã loại bỏ {duplicates} ảnh trùng lặp MD5.")
    print(f"[Dataset:{root.name}] Tổng số ảnh hợp lệ: {len(paths)} (no={labels.count(0)}, yes={labels.count(1)})")
    return paths, labels


def split_train_val(
    paths: list[Path],
    labels: list[int],
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """Chia tập Training thành Train / Val có phân tầng (Stratified)."""
    x_train, x_val, y_train, y_val = train_test_split(
        paths, labels, test_size=val_ratio, stratify=labels, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val)


def split_dataset(
    paths: list[Path],
    labels: list[int],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """Chia dữ liệu theo tỷ lệ Train / Val / Test có phân tầng (Stratified)."""
    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=(val_ratio + test_ratio), stratify=labels, random_state=seed
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=rel_test, stratify=y_temp, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


class BrainMRIDataset(Dataset):
    """Dataset ảnh MRI não (ảnh xám 1 kênh), hỗ trợ tiền xử lý và Augmentation nhẹ cho tập train."""

    def __init__(
        self,
        paths: list[Path],
        labels: list[int],
        img_size: int = 224,
        augment: bool = False,
        preprocess: bool = False,
    ):
        self.paths = paths
        self.labels = labels
        self.img_size = img_size
        self.augment = augment
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def _augment_image(self, img: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:
            img = np.fliplr(img).copy()

        if random.random() < 0.5:
            angle = random.uniform(-12.0, 12.0)
            h, w = img.shape
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if random.random() < 0.5:
            # Hiệu chỉnh Gamma (Power-Law) mô phỏng sự khác biệt độ sáng giữa các máy MRI
            gamma = random.uniform(0.85, 1.15)
            norm = img.astype(np.float32) / 255.0
            img = np.clip((norm ** gamma) * 255.0, 0, 255).astype(np.uint8)

        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("L")
        arr = np.array(img, dtype=np.uint8)

        if self.preprocess:
            arr = preprocess_mri(arr)

        arr = cv2.resize(arr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            arr = self._augment_image(arr)

        # Chuẩn hóa về [-1, 1]
        tensor = torch.from_numpy(arr).float().unsqueeze(0) / 255.0
        tensor = (tensor - 0.5) / 0.5
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


def create_synthetic_dataset(target_dir: str | Path, num_per_class: int = 30, img_size: int = 224):
    """
    Tạo dữ liệu MRI giả lập phục vụ kiểm thử pipeline (--smoke_test) khi chưa tải dataset thật.
    """
    root = Path(target_dir)
    for cls_name in CLASS_NAMES:
        (root / cls_name).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    yy, xx = np.ogrid[:img_size, :img_size]
    center = img_size // 2
    brain_mask = ((xx - center) ** 2 / (img_size * 0.34) ** 2 + (yy - center) ** 2 / (img_size * 0.40) ** 2) <= 1.0

    for cls_name in CLASS_NAMES:
        for i in range(num_per_class):
            img = np.zeros((img_size, img_size), dtype=np.uint8)
            noise = rng.normal(95, 15, size=(img_size, img_size))
            img[brain_mask] = np.clip(noise[brain_mask], 30, 170).astype(np.uint8)

            if cls_name == "yes":
                tx = int(rng.integers(center - img_size // 6, center + img_size // 6))
                ty = int(rng.integers(center - img_size // 6, center + img_size // 6))
                r = int(rng.integers(img_size // 14, img_size // 9))
                cv2.circle(img, (tx, ty), r, int(rng.integers(200, 245)), -1)

            Image.fromarray(img).save(root / cls_name / f"sample_{i:03d}.png")
    print(f"[SmokeTest] Đã tạo {num_per_class * 2} ảnh giả lập tại: {root}")
