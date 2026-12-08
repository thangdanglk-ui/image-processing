# HỆ THỐNG PHÁT HIỆN KHỐI U NÃO TRÊN ẢNH MRI (BRAIN TUMOR DETECTION)

> **Kiến trúc:** Thuần PyTorch From Scratch (Không dùng Pretrained ImageNet) • Custom Residual + SE-Block CNN • Tự cài đặt Grad-CAM • Web Demo FastAPI  
> **Mở rộng:** Tích hợp sẵn kiến trúc U-Net thuần PyTorch cho bài toán Segmentation tách vùng u não.

---

## 1. CẤU TRÚC THƯ MỤC DỰ ÁN

```text
brain-tumor-detection/
├── README.md
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── cnn_model.py        # Mạng BrainTumorCNN (Residual + SE-Block + GlobalAvgPool)
│   ├── gradcam.py          # Grad-CAM tự viết thuần PyTorch (Forward/Backward Hooks)
│   ├── unet_model.py       # (Mở rộng) Mạng U-Net thuần PyTorch cho Segmentation
│   └── weights/            # Chứa trọng số mô hình (.pth) và biểu đồ huấn luyện
├── scripts/
│   ├── __init__.py
│   ├── dataset.py          # Dataset loader, lọc ảnh trùng MD5 chống rò rỉ dữ liệu & Augmentation
│   ├── train.py            # Huấn luyện từ đầu (From Scratch) với CosineAnnealingLR & Early Stopping
│   └── evaluate.py         # Đánh giá Accuracy, Precision, Recall, F1, ROC-AUC & Confusion Matrix
├── app/
│   ├── __init__.py
│   ├── main.py             # FastAPI server cung cấp API dự đoán & Grad-CAM overlay
│   └── static/
│       └── index.html      # Giao diện Web Demo upload ảnh MRI & xem heatmap Grad-CAM
└── dataset/
    └── raw/                # Đặt 2 thư mục yes/ (có u) và no/ (không u) tại đây
```

---

## 2. HƯỚNG DẪN CÀI ĐẶT & SỬ DỤNG

### Bước 1: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị dữ liệu
Tải bộ **Brain Tumor MRI Dataset** (ví dụ từ Kaggle) và giải nén vào `dataset/raw/` theo cấu trúc:
```text
dataset/raw/
├── yes/    # Ảnh MRI có khối u
└── no/     # Ảnh MRI không có khối u
```

### Bước 3: Huấn luyện mô hình từ đầu (From Scratch)
```powershell
python -m scripts.train --data_dir dataset/raw --epochs 30 --batch_size 32 --img_size 224
```
* Lưu ý: Có thể thêm cờ `--smoke_test` để chạy thử pipeline với dữ liệu giả lập ngay cả khi chưa tải dataset.

### Bước 4: Đánh giá mô hình trên tập Test
```powershell
python -m scripts.evaluate --data_dir dataset/raw --weights models/weights/best_brain_tumor_cnn.pth
```

### Bước 5: Khởi chạy Web Demo (Grad-CAM Overlay)
```powershell
uvicorn app.main:app --reload --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000` để tải ảnh MRI lên, xem kết quả dự đoán và điều chỉnh độ mờ lớp phủ Grad-CAM.
