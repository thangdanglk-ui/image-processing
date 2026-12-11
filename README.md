# HỆ THỐNG PHÁT HIỆN KHỐI U NÃO TRÊN ẢNH MRI (BRAIN TUMOR DETECTION)

> **Phạm vi chính:** Phân loại nhị phân ảnh MRI (`no` / `yes`) bằng CNN thuần PyTorch From Scratch (không dùng Pretrained ImageNet) + Custom Residual + SE-Block + Tự cài đặt Grad-CAM + Web Demo FastAPI.  
> **Mở rộng tham khảo:** File `models/unet_model.py` chỉ chứa kiến trúc U-Net thuần PyTorch chuẩn bị sẵn làm tham khảo (chưa huấn luyện và không nằm trong pipeline đánh giá chính).

---

## 1. YÊU CẦU MÔI TRƯỜNG & CẤU TRÚC THƯ MỤC

* **Python:** `>= 3.9` (do sử dụng union type `X | Y` và `argparse.BooleanOptionalAction`).

```text
brain-tumor-detection/
├── README.md
├── requirements.txt
├── train_colab.ipynb              # Notebook huấn luyện trên Colab/Kaggle
├── ablation_colab.ipynb           # Notebook chạy thực nghiệm Ablation
├── models/
│   ├── __init__.py
│   ├── cnn_model.py               # BrainTumorCNN (Residual + SE-Block) & PlainCNN (Baseline CNN)
│   ├── gradcam.py                 # Grad-CAM tự viết thuần PyTorch (Forward/Full Backward Hooks)
│   ├── unet_model.py              # [Tham khảo chưa huấn luyện] Kiến trúc U-Net
│   └── weights/                   # Trọng số mô hình (.pth) và Confusion Matrix
├── scripts/
│   ├── __init__.py
│   ├── preprocessing.py           # Crop ROI (Otsu), Median Filter 3x3, CLAHE
│   ├── dataset.py                 # Dataset loader, lọc trùng MD5 & Augmentation (Flip, Rotate, Gamma)
│   ├── train.py                   # Huấn luyện từ đầu với CosineAnnealingLR & tùy chọn --patience
│   ├── evaluate.py                # Đánh giá Accuracy, Precision, Recall, F1, ROC-AUC & Confusion Matrix
│   ├── predict.py                 # Dự đoán 1 ảnh MRI + lưu Grad-CAM overlay qua CLI
│   ├── baseline_classical.py      # Baseline truyền thống (Sobel HOG + Histogram + SVM RBF)
│   └── error_and_robustness.py    # Phân tích lỗi & đánh giá độ bền vững (nhiễu, mờ, gamma)
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI server cung cấp API dự đoán, ảnh trung gian & Grad-CAM
│   └── static/
│       └── index.html             # Giao diện Web Demo
├── docs/                          # Kết quả log, CSV, biểu đồ & EXPERIMENT_MANIFEST.md
└── dataset/
    ├── train/                     # Đặt 2 thư mục yes/ (có u) và no/ (không u) tại đây
    └── test/                      # Tập kiểm thử độc lập gồm yes/ và no/
```

---

## 2. HƯỚNG DẪN CÀI ĐẶT & SỬ DỤNG

### Bước 1: Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị dữ liệu
Tải bộ **Brain Tumor MRI Dataset** (Kaggle) và đặt theo cấu trúc mặc định:
```text
dataset/
├── train/
│   ├── yes/    # Ảnh MRI có khối u
│   └── no/     # Ảnh MRI không có khối u
└── test/
    ├── yes/
    └── no/
```

### Bước 3: Huấn luyện mô hình từ đầu (From Scratch)
```powershell
python -m scripts.train --train_dir dataset/train --test_dir dataset/test --epochs 30 --batch_size 32 --img_size 224
```
* Bật tiền xử lý (Crop ROI + Median + CLAHE): thêm `--preprocess`.
* Bật Early Stopping (mặc định tắt `--patience 0`): thêm ví dụ `--patience 7` (theo dõi `val_acc`).
* Chạy thử pipeline không cần dataset thật (tự cô lập trong thư mục tạm, không ghi đè weights thật):
```powershell
python -m scripts.train --smoke_test --epochs 2
```

### Bước 4: Đánh giá mô hình trên tập Test
```powershell
python -m scripts.evaluate --test_dir dataset/test --weights models/weights/best_brain_tumor_cnn.pth --model auto
```
* Có thể ép bật/tắt tiền xử lý bằng `--preprocess` hoặc `--no-preprocess` (mặc định đọc từ checkpoint).
* Có thể chỉ định tường minh `--model brain_tumor_cnn` hoặc `--model plain_cnn`, và `--out_cm <đường_dẫn_ảnh>` để không ghi đè biểu đồ cũ.

### Bước 5: Dự đoán 1 ảnh qua CLI
```powershell
python -m scripts.predict --image path/to/mri.jpg --weights models/weights/best_brain_tumor_cnn.pth --save_cam out_cam.png
```

### Bước 6: Khởi chạy Web Demo (Grad-CAM Overlay)
```powershell
python -m uvicorn app.main:app --reload --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000` để tải ảnh MRI lên, xem kết quả dự đoán, các ảnh trung gian từng bước tiền xử lý và điều chỉnh độ mờ lớp phủ Grad-CAM.
* **Cơ chế tự động ghép cặp Model theo checkbox `Tiền xử lý`**:
  * **Bật Tiền xử lý (mặc định):** xử lý ảnh qua `Crop ROI + Median 3×3 + CLAHE` và suy luận bằng `models/weights/ablation/BrainTumorCNN_Preprocess.pth`.
  * **Tắt Tiền xử lý:** giữ ảnh gốc (Raw) và suy luận bằng `models/weights/best_brain_tumor_cnn.pth`.
  * Nếu checkpoint tương ứng với chế độ được chọn chưa nạp được, API `/predict` trả về HTTP `503` (không fallback chéo để tránh lệch dữ liệu train–test).
