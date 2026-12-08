import base64
import io
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from models.cnn_model import BrainTumorCNN
from models.gradcam import GradCAM, overlay_gradcam
from scripts.preprocessing import (
    apply_clahe,
    apply_median_filter,
    crop_brain_roi,
    preprocess_mri,
)

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "models" / "weights" / "best_brain_tumor_cnn.pth"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="Brain Tumor Detection (Pure PyTorch + Grad-CAM)")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
DEFAULT_PREPROCESS = False
MODEL = BrainTumorCNN(in_channels=1, num_classes=2).to(DEVICE)
WEIGHTS_LOADED = False

if WEIGHTS_PATH.exists():
    ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
    MODEL.load_state_dict(ckpt["model_state_dict"])
    IMG_SIZE = int(ckpt.get("img_size", 224))
    DEFAULT_PREPROCESS = bool(ckpt.get("preprocess", False))
    WEIGHTS_LOADED = True

MODEL.eval()
GRAD_CAM = GradCAM(MODEL, target_layer=MODEL.stage4)


def _encode_png_b64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return STATIC_INDEX.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "weights_loaded": WEIGHTS_LOADED,
        "default_preprocess": DEFAULT_PREPROCESS,
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    alpha: float = Form(0.45),
    preprocess: bool | None = Form(None),
):
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    except Exception:
        return JSONResponse({"error": "File tải lên không phải ảnh hợp lệ."}, status_code=400)

    t0 = time.perf_counter()
    raw_arr = np.array(pil_img, dtype=np.uint8)

    # Tạo đầy đủ các ảnh trung gian của từng bước xử lý (phục vụ minh họa trực quan)
    roi_arr = crop_brain_roi(raw_arr)
    median_arr = apply_median_filter(roi_arr, ksize=3)
    clahe_arr = apply_clahe(median_arr, clip_limit=2.0, tile_grid_size=(8, 8))

    use_prep = DEFAULT_PREPROCESS if preprocess is None else preprocess
    model_input_arr = clahe_arr if use_prep else raw_arr
    gray_arr = cv2.resize(model_input_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(gray_arr).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = ((tensor - 0.5) / 0.5).to(DEVICE)

    cam, pred_class, confidence = GRAD_CAM.generate(tensor)
    overlay_rgb = overlay_gradcam(gray_arr, cam, alpha=float(np.clip(alpha, 0.0, 1.0)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(elapsed_ms, 1e-3)

    label_text = "Có khối u (Tumor)" if pred_class == 1 else "Không có khối u (No Tumor)"
    return {
        "pred_class": pred_class,
        "label": label_text,
        "confidence": round(confidence * 100.0, 2),
        "inference_ms": round(elapsed_ms, 1),
        "fps": round(fps, 1),
        "preprocess_used": use_prep,
        "weights_loaded": WEIGHTS_LOADED,
        "original_b64": _encode_png_b64(cv2.resize(raw_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)),
        "roi_b64": _encode_png_b64(cv2.resize(roi_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)),
        "median_b64": _encode_png_b64(cv2.resize(median_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)),
        "clahe_b64": _encode_png_b64(cv2.resize(clahe_arr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)),
        "model_input_b64": _encode_png_b64(gray_arr),
        "gradcam_b64": _encode_png_b64(overlay_rgb),
    }
