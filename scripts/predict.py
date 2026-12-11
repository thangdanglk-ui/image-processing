import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from models.cnn_model import BrainTumorCNN
from models.gradcam import GradCAM, overlay_gradcam
from scripts.preprocessing import preprocess_mri


def main():
    parser = argparse.ArgumentParser(description="Dự đoán 1 ảnh MRI kèm Grad-CAM từ dòng lệnh")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn ảnh MRI cần kiểm tra")
    parser.add_argument("--weights", type=str, default="models/weights/best_brain_tumor_cnn.pth")
    parser.add_argument("--save_cam", type=str, default="", help="Đường dẫn lưu ảnh Grad-CAM overlay (tùy chọn)")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument(
        "--preprocess",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật/tắt tiền xử lý (--preprocess / --no-preprocess). Mặc định đọc từ checkpoint.",
    )
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    img_size = int(ckpt.get("img_size", 224))
    use_prep = bool(ckpt.get("preprocess", False)) if args.preprocess is None else args.preprocess

    model = BrainTumorCNN(in_channels=1, num_classes=2).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    arr = np.array(Image.open(img_path).convert("L"), dtype=np.uint8)
    if use_prep:
        arr = preprocess_mri(arr)
    gray_arr = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    tensor = torch.from_numpy(gray_arr).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = ((tensor - 0.5) / 0.5).to(device)

    gradcam = GradCAM(model, model.stage4)
    try:
        cam, pred_class, confidence = gradcam.generate(tensor)
    finally:
        gradcam.remove_hooks()
    label_text = "Có khối u (yes)" if pred_class == 1 else "Không có khối u (no)"

    print(f"Ảnh       : {img_path.name}")
    print(f"Dự đoán   : {label_text}")
    print(f"Độ tin cậy: {confidence * 100:.2f}%")

    if args.save_cam:
        overlay = overlay_gradcam(gray_arr, cam, alpha=args.alpha)
        out_path = Path(args.save_cam)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(out_path)
        print(f"Đã lưu Grad-CAM overlay tại: {out_path}")


if __name__ == "__main__":
    main()
