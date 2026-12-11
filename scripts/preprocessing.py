import cv2
import numpy as np


def _validate_gray_uint8(gray: np.ndarray, func_name: str = "preprocess") -> None:
    """
    Kiểm tra hợp đồng đầu vào: bắt buộc ảnh xám 2D kiểu np.uint8, không rỗng.
    Tránh ép kiểu ngầm với ảnh float (không rõ dải [0,1], [0,255] hay [-1,1]) hoặc uint16.
    """
    if not isinstance(gray, np.ndarray):
        raise TypeError(f"{func_name}: đầu vào phải là numpy.ndarray, nhận {type(gray).__name__}.")
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"{func_name}: yêu cầu ảnh xám 2D không rỗng, nhận shape={gray.shape}.")
    if gray.dtype != np.uint8:
        raise TypeError(f"{func_name}: yêu cầu dtype=uint8, nhận {gray.dtype}.")


def crop_brain_roi(gray: np.ndarray, pad: int = 8) -> np.ndarray:
    """
    Cắt sát vùng não (ROI) để loại bỏ phần nền đen thừa xung quanh hộp sọ:
    - Làm mờ nhẹ Gaussian 5x5 + phân ngưỡng Otsu tách vùng não khỏi nền đen.
    - Chọn contour có diện tích lớn nhất làm vùng não và cắt theo bounding box.
    """
    _validate_gray_uint8(gray, "crop_brain_roi")
    if int(gray.min()) == int(gray.max()):
        return gray

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray

    largest = max(contours, key=cv2.contourArea)
    h, w = gray.shape
    area = cv2.contourArea(largest)
    if area < 0.05 * (h * w) or area > 0.95 * (h * w):
        return gray

    x, y, bw, bh = cv2.boundingRect(largest)
    if bw * bh > 0.95 * (h * w):
        return gray

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    return gray[y1:y2, x1:x2]


def apply_median_filter(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Lọc trung vị (Median Filter) khử nhiễu xung rời rạc nhưng vẫn bảo toàn biên khối u."""
    _validate_gray_uint8(gray, "apply_median_filter")
    return cv2.medianBlur(gray, ksize)


def apply_clahe(
    gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Cân bằng Histogram cục bộ giới hạn tương phản (CLAHE):
    Tăng tương phản mô não và khối u mà không làm cháy nền đen như Global HE.
    """
    _validate_gray_uint8(gray, "apply_clahe")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def preprocess_mri(
    gray: np.ndarray,
    enable_crop: bool = True,
    enable_median: bool = True,
    enable_clahe: bool = True,
) -> np.ndarray:
    """
    Pipeline tiền xử lý chuẩn cho ảnh MRI não:
    1. Cắt ROI vùng não (loại bỏ nền đen thừa)
    2. Lọc trung vị 3x3 (khử nhiễu, giữ biên)
    3. CLAHE (tăng tương phản cục bộ)
    """
    _validate_gray_uint8(gray, "preprocess_mri")
    out = gray
    if enable_crop:
        out = crop_brain_roi(out)
    if enable_median:
        out = apply_median_filter(out, ksize=3)
    if enable_clahe:
        out = apply_clahe(out, clip_limit=2.0, tile_grid_size=(8, 8))
    return out
