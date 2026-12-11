# Bảng Truy Nguyên Thực Nghiệm & Checkpoint (`EXPERIMENT_MANIFEST`)

> Tài liệu này chỉ ghi nhận các thông tin **đã đối chiếu trực tiếp** từ file checkpoint, log và CSV trong workspace. Mọi liên kết chưa đủ bằng chứng truy nguyên trực tiếp sẽ được ghi rõ **"Chưa xác minh"**.

---

## 1. Metadata các Checkpoint trong `models/weights/`

| File Checkpoint | Kiến trúc | `epoch` | `val_acc` | `img_size` | `preprocess` trong metadata | Số tham số (`state_dict`) | Trạng thái kiểm tra |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `models/weights/best_brain_tumor_cnn.pth` | `BrainTumorCNN` | 25 | `0.99018` | 224 | *Không có key* (mặc định `False`) | 1,248,098 (82 keys) | **Đã xác minh** `load_state_dict(..., strict=True)` |
| `models/weights/ablation/BrainTumorCNN_Preprocess.pth` | `BrainTumorCNN` | 14 | `0.98896` | 224 | `True` | 1,248,098 (82 keys) | **Đã xác minh** `load_state_dict(..., strict=True)` |
| `models/weights/ablation/BrainTumorCNN_Raw.pth` | `BrainTumorCNN` | 17 | `0.98773` | 224 | `False` | 1,248,098 (82 keys) | **Đã xác minh** `load_state_dict(..., strict=True)` |
| `models/weights/ablation/PlainCNN_Raw.pth` | `PlainCNN` | 20 | `0.97914` | 224 | `False` | 1,182,434 (56 keys) | **Đã xác minh** `load_state_dict(..., strict=True)` |

---

## 2. Đối chiếu các Bảng Kết Quả trong `docs/`

| Artifact kết quả | Số liệu chính | Nguồn & cấu hình ghi nhận trong log/CSV | Truy nguyên tới file `.pth` cụ thể |
| :--- | :--- | :--- | :--- |
| `docs/training_log.txt` | Best Val Acc `0.9902` (Epoch 25); Test Acc `0.9659`, Prec `1.0000`, Rec `0.9544`, F1 `0.9767`, AUC `0.9966` | Train 4,614 / Val 815 / Test 1,584 (sau lọc trùng MD5: loại 16 Testing, 171 Training); `BrainTumorCNN`, 25 epochs, LR 0.001, Tesla T4 (`2026-11-29`) | **Khớp metadata** với `models/weights/best_brain_tumor_cnn.pth` (`epoch=25`, `val_acc=0.99018`) |
| `docs/ablation/ablation_results.csv` & `ablation_log.txt` | `PlainCNN_Raw`: `0.9198`<br>`BrainTumorCNN_Raw`: `0.9615`<br>`BrainTumorCNN_Preprocess`: `0.9684` | Train 4,614 / Val 815 / Test 1,584 (`2026-12-04`) | **Khớp `val_acc`** với 3 checkpoint trong `models/weights/ablation/` (`0.9791`, `0.9877`, `0.9890`) |
| `docs/baseline_classical_results.csv` | `Classical Baseline (HOG + Hist + SVM)`: Acc `0.9823`, Prec `0.9991`, Rec `0.9772`, F1 `0.9880`, AUC `0.9964` | `scripts/baseline_classical.py`: `img_size=128`, `use_prep=True`, SVM RBF (`C=2.0`, `class_weight="balanced"`) | Không dùng `.pth` (mô hình SVM cổ điển) |
| `docs/robustness_results.csv` | Clean Acc `0.9665`, AUC `0.9966`; Gaussian noise ($\sigma=15$) Acc `0.5448`, Rec `0.3978`, AUC `0.9461`; Blur `0.9634`; Gamma 1.4 `0.9394`; Gamma 0.7 `0.9419` | `scripts/error_and_robustness.py` (5 kịch bản trên tập Test) | **Chưa xác minh** checkpoint cụ thể sinh ra CSV này (Clean Acc `0.9665` gần `0.9659` nhưng khác `0.9659` và `0.9684`, không có log đính kèm tên file `.pth`) |

---

## 3. Lưu ý Khoa học & Giới hạn Tái lập

1. **Lọc trùng MD5 (`scripts/dataset.py`):** Loại bỏ chính xác các file trùng byte-for-byte giữa Test và Train/Val, nhưng **không** phát hiện được ảnh cùng nguồn đã bị resize, đổi định dạng nén hoặc chỉnh độ sáng.
2. **Tính tái lập (Reproducibility):** Các checkpoint cũ được huấn luyện trước khi bổ sung `random.seed(seed)` và `torch.cuda.manual_seed_all(seed)` trong `scripts/train.py`; ngoài ra khi `num_workers=0` và chưa bật các cờ deterministic CUDA, kết quả giữa các lần train trên GPU có thể chênh lệch nhỏ.
3. **So sánh Baseline SVM (`98.23%`) vs CNN (`96.59%–96.84%`):**
   * `baseline_classical.py` sử dụng đặc trưng thủ công (Sobel HOG + Histogram mức xám) kèm tiền xử lý (`use_prep=True`) và SVM RBF trên tập dữ liệu cỡ trung bình (~4,614 ảnh train), cho độ chính xác phân loại rất cao trên ảnh sạch.
   * `BrainTumorCNN` được thiết kế thuần PyTorch **from scratch** (không pretrained ImageNet) để học đặc trưng trực tiếp và cung cấp bản đồ giải thích không gian **Grad-CAM** chỉ ra vị trí vùng khối u.
4. **Suy giảm khi gặp nhiễu Gaussian ($\sigma=15$):** Accuracy giảm mạnh còn `54.48%` (Recall `39.78%`, trong khi ROC-AUC vẫn đạt `0.9461`) cho thấy mô hình vẫn giữ khả năng xếp hạng tương đối tốt nhưng bị lệch ngưỡng quyết định khi ảnh có nhiễu hạt mà chưa được augment nhiễu Gaussian lúc huấn luyện.
