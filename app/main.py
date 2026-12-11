import base64
import io
import logging
import threading
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from models.cnn_model import BrainTumorCNN
from models.gradcam import GradCAM, overlay_gradcam
from scripts.preprocessing import (
    apply_clahe,
    apply_median_filter,
    crop_brain_roi,
)

logger = logging.getLogger("brain_tumor_app")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_WEIGHTS_PATH = BASE_DIR / "models" / "weights" / "best_brain_tumor_cnn.pth"
PREP_WEIGHTS_PATH = BASE_DIR / "models" / "weights" / "ablation" / "BrainTumorCNN_Preprocess.pth"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_PIXELS = 25_000_000  # 25 MP
READ_CHUNK_BYTES = 65536

app = FastAPI(title="Brain Tumor Detection (Pure PyTorch + Grad-CAM)")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PREDICT_LOCK = threading.Lock()


def _load_slot(weights_path: Path, default_img_size: int = 224) -> dict:
    model = BrainTumorCNN(in_channels=1, num_classes=2).to(DEVICE)
    loaded = False
    error: str | None = None
    img_size = default_img_size

    if weights_path.exists():
        try:
            ckpt = torch.load(weights_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            img_size = int(ckpt.get("img_size", default_img_size))
            loaded = True
        except Exception as exc:
            error = f"Không thể nạp trọng số từ {weights_path.name}: {exc}"
            logger.exception(error)
    else:
        error = f"Không tìm thấy file trọng số: {weights_path}"
        logger.warning(error)

    model.eval()
    grad_cam = GradCAM(model, target_layer=model.stage4)
    return {
        "name": weights_path.name,
        "model": model,
        "grad_cam": grad_cam,
        "img_size": img_size,
        "loaded": loaded,
        "error": error,
    }


RAW_SLOT = _load_slot(RAW_WEIGHTS_PATH)
PREP_SLOT = _load_slot(PREP_WEIGHTS_PATH)

DEFAULT_PREPROCESS = PREP_SLOT["loaded"]
WEIGHTS_LOADED = PREP_SLOT["loaded"] or RAW_SLOT["loaded"]
LOAD_ERROR = "; ".join(e for e in (PREP_SLOT["error"], RAW_SLOT["error"]) if e) or None


class _PayloadTooLargeError(Exception):
    pass


class _InvalidImageError(Exception):
    pass


def _encode_png_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _decode_gray_image(raw_bytes: bytes) -> np.ndarray:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                w, h = opened.size
                if w <= 0 or h <= 0:
                    raise _InvalidImageError("Kích thước ảnh không hợp lệ.")
                if w * h > MAX_IMAGE_PIXELS:
                    raise _PayloadTooLargeError(
                        f"Độ phân giải ảnh ({w}x{h}) vượt giới hạn {MAX_IMAGE_PIXELS:,} pixels."
                    )
                pil_img = ImageOps.exif_transpose(opened).convert("L")
                return np.array(pil_img, dtype=np.uint8)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise _PayloadTooLargeError("Ảnh vượt quá giới hạn pixel cho phép.") from exc
    except (_PayloadTooLargeError, _InvalidImageError):
        raise
    except Exception as exc:
        raise _InvalidImageError("File tải lên không phải ảnh hợp lệ.") from exc


def _process_prediction(
    raw_bytes: bytes,
    alpha: float,
    use_prep: bool,
    slot: dict,
    t_req_start: float,
) -> dict:
    raw_arr = _decode_gray_image(raw_bytes)
    img_size = slot["img_size"]

    # Tạo đầy đủ các ảnh trung gian của từng bước xử lý (phục vụ minh họa trực quan)
    roi_arr = crop_brain_roi(raw_arr)
    median_arr = apply_median_filter(roi_arr, ksize=3)
    clahe_arr = apply_clahe(median_arr, clip_limit=2.0, tile_grid_size=(8, 8))

    model_input_arr = clahe_arr if use_prep else raw_arr
    gray_arr = cv2.resize(model_input_arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(gray_arr).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = ((tensor - 0.5) / 0.5).to(DEVICE)

    with PREDICT_LOCK:
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_inf_start = time.perf_counter()
        cam, pred_class, confidence = slot["grad_cam"].generate(tensor)
        overlay_rgb = overlay_gradcam(gray_arr, cam, alpha=float(np.clip(alpha, 0.0, 1.0)))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

    label_text = "Có khối u (Tumor)" if pred_class == 1 else "Không có khối u (No Tumor)"
    payload = {
        "pred_class": pred_class,
        "label": label_text,
        "confidence": round(confidence * 100.0, 2),
        "inference_ms": round(inference_ms, 1),
        "preprocess_used": use_prep,
        "model_used": slot["name"],
        "weights_loaded": True,
        "original_b64": _encode_png_b64(cv2.resize(raw_arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)),
        "roi_b64": _encode_png_b64(cv2.resize(roi_arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)),
        "median_b64": _encode_png_b64(cv2.resize(median_arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)),
        "clahe_b64": _encode_png_b64(cv2.resize(clahe_arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)),
        "model_input_b64": _encode_png_b64(gray_arr),
        "gradcam_b64": _encode_png_b64(overlay_rgb),
    }
    server_ms = (time.perf_counter() - t_req_start) * 1000.0
    payload["server_ms"] = round(server_ms, 1)
    return payload


@app.get("/", response_class=HTMLResponse)
def index():
    return STATIC_INDEX.read_text(encoding="utf-8")


@app.get("/health")
def health():
    any_loaded = PREP_SLOT["loaded"] or RAW_SLOT["loaded"]
    return {
        "status": "ok" if (PREP_SLOT["loaded"] and RAW_SLOT["loaded"]) else ("degraded" if any_loaded else "unavailable"),
        "weights_loaded": any_loaded,
        "prep_weights_loaded": PREP_SLOT["loaded"],
        "raw_weights_loaded": RAW_SLOT["loaded"],
        "load_error": LOAD_ERROR,
        "default_preprocess": PREP_SLOT["loaded"],
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    alpha: float = Form(0.45),
    preprocess: bool | None = Form(None),
):
    t_req_start = time.perf_counter()
    use_prep = DEFAULT_PREPROCESS if preprocess is None else preprocess
    slot = PREP_SLOT if use_prep else RAW_SLOT

    if not slot["loaded"]:
        return JSONResponse(
            {"error": slot["error"] or f"Mô hình {'Preprocess' if use_prep else 'Raw'} chưa sẵn sàng."},
            status_code=503,
        )

    chunks = bytearray()
    while True:
        chunk = await file.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        if len(chunks) + len(chunk) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {"error": f"Dung lượng file vượt giới hạn {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."},
                status_code=413,
            )
        chunks.extend(chunk)

    try:
        result = await run_in_threadpool(
            _process_prediction,
            bytes(chunks),
            alpha,
            use_prep,
            slot,
            t_req_start,
        )
        return result
    except _PayloadTooLargeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=413)
    except _InvalidImageError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
