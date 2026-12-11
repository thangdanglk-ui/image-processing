# Nhật Ký Cập Nhật Project (`c4b6e31` $\rightarrow$ Hiện tại)

> Tài liệu này tổng hợp toàn bộ các thay đổi đã thực hiện so với commit trước (`c4b6e31`), giúp các thành viên trong nhóm sau khi `git pull` nắm rõ phần nào đã sửa, lý do sửa, và cách chạy lại Web Demo / CLI.

---

## 1. Tóm tắt nhanh các điểm nâng cấp chính

1. **Web Demo hỗ trợ 2-Model tự động khớp cặp (tránh lỗi Train–Test Mismatch)**:
   * **Tick `Tiền xử lý` (mặc định bật)**: Tiền xử lý ảnh (`Crop ROI + Median 3×3 + CLAHE`) $\rightarrow$ suy luận bằng `models/weights/ablation/BrainTumorCNN_Preprocess.pth` (`96.84%`).
   * **Bỏ tick `Tiền xử lý`**: Giữ ảnh gốc (Raw) $\rightarrow$ suy luận bằng `models/weights/best_brain_tumor_cnn.pth` (`96.59%`).
2. **Gia cố Backend FastAPI & Frontend**: Chặn dự đoán bừa khi thiếu weights (`503`), tránh race condition Grad-CAM (`PREDICT_LOCK`), không chặn event loop (`run_in_threadpool`), giới hạn upload 15 MB / ảnh 25 MP (`413`), hỗ trợ xoay ảnh EXIF, hiển thị lỗi inline và tên model đang dùng.
3. **Bảo vệ checkpoint & sửa CLI trong `scripts/`**: Cô lập `--smoke_test` vào thư mục tạm (không ghi đè weights thật), sửa cờ `--preprocess`/`--no-preprocess` 3 trạng thái, hỗ trợ `--model` cho `PlainCNN`, và kiểm tra chặt kiểu ảnh `uint8` 2D.
4. **Đồng bộ `README.md`, `requirements.txt` và bổ sung `docs/EXPERIMENT_MANIFEST.md`**.

---

## 2. Chi tiết thay đổi theo từng file

### A. Web Demo (`app/`)
* **[app/main.py](app/main.py)**
  * Nạp độc lập 2 slot mô hình `RAW_SLOT` (`best_brain_tumor_cnn.pth`) và `PREP_SLOT` (`ablation/BrainTumorCNN_Preprocess.pth`), mỗi slot có `GradCAM` hook riêng.
  * Bọc `try/except` khi load `.pth`; `/health` trả trạng thái `ok` / `degraded` / `unavailable` kèm `prep_weights_loaded` và `raw_weights_loaded`.
  * `/predict` chọn slot theo `preprocess` và trả **HTTP `503`** nếu slot tương ứng chưa nạp được (không fallback chéo sang model khác).
  * Chạy xử lý ảnh & PyTorch trong `run_in_threadpool` kết hợp `PREDICT_LOCK` (`threading.Lock`) để an toàn đồng thời.
  * Đọc file upload theo chunk 64 KB (vượt **15 MB** trả `413`), kiểm tra kích thước pixel trước giải mã (vượt **25 MP** hoặc `DecompressionBombWarning/Error` trả `413` mà không thay đổi `Image.MAX_IMAGE_PIXELS` toàn cục), xử lý `ImageOps.exif_transpose`.
  * Tách riêng `inference_ms` (có `torch.cuda.synchronize()` nếu dùng CUDA) và `server_ms`, trả thêm `model_used` trong JSON.
* **[app/static/index.html](app/static/index.html)**
  * Khóa `prepCheck` và `predictBtn` bằng `healthReady` cho đến khi `/health` phản hồi xong (và mở lại trong cả `.then()` lẫn `.catch()` để không bị khóa vĩnh viễn khi lỗi mạng).
  * Cảnh báo `warnBox` kích hoạt khi `d.status !== "ok"`, nêu rõ model nào bị thiếu (`Preprocess` / `Raw`) và lưu ý chọn chế độ lỗi sẽ trả `503`.
  * Hiển thị thêm tên checkpoint thực tế (`Model: ...`) cạnh `Độ tin cậy` và `Thời gian`, cập nhật nhãn checkbox `Tiền xử lý (Crop + Median + CLAHE) — Tự chọn Model tương ứng`, và thêm khung báo lỗi inline `#errorBox`.

### B. Scripts Xử lý ảnh, Train & Evaluate (`scripts/`)
* **[scripts/train.py](scripts/train.py)**
  * Cô lập `--smoke_test` vào `tempfile.TemporaryDirectory` tự dọn; chuẩn hóa đường dẫn `--out_dir` bằng `.resolve()` và `samefile()` để **không bao giờ ghi đè** `models/weights/best_brain_tumor_cnn.pth`.
  * Bổ sung `random.seed(seed)` và `torch.cuda.manual_seed_all(seed)` trong `set_seed()`.
  * Thêm tùy chọn `--patience` (mặc định `0` = tắt; khi `> 0` dùng so sánh chặt `va_acc > best_val_acc` để dừng sớm).
* **[scripts/preprocessing.py](scripts/preprocessing.py)**
  * Thêm `_validate_gray_uint8()` yêu cầu ảnh xám 2D `np.uint8` không rỗng (raise `TypeError`/`ValueError` nếu nhận `float`, `uint16`, ảnh 3D).
  * Thêm guard trong `crop_brain_roi()` cho ảnh đơn sắc (`min == max`) và contour/bounding box chiếm `> 95%` diện tích ảnh.
* **[scripts/evaluate.py](scripts/evaluate.py)**
  * Thêm `--model auto|brain_tumor_cnn|plain_cnn` để đánh giá được cả `PlainCNN` trong `ablation/`.
  * Đổi `--preprocess` thành cờ 3 trạng thái (`--preprocess` / `--no-preprocess` / `None` đọc từ checkpoint).
  * Thêm `--out_cm` (mặc định đặt tên `confusion_matrix_<tên_weights>.png`) và bật `strict=True` cho `load_state_dict`.
* **[scripts/predict.py](scripts/predict.py)**
  * Đổi `--preprocess` thành cờ 3 trạng thái tương tự `evaluate.py`, bật `strict=True` và gọi `gradcam.remove_hooks()` trong `try...finally`.

### C. Tài liệu & Truy nguyên (`README.md`, `requirements.txt`, `docs/`)
* **[README.md](README.md)**: Cập nhật yêu cầu `Python >= 3.9`, cấu trúc `dataset/train` & `dataset/test`, toàn bộ lệnh CLI khớp với `argparse` thực tế, chính sách `--patience`, cơ chế 2-model trên Web Demo ở Bước 6, và ghi chú `models/unet_model.py` là kiến trúc tham khảo chưa huấn luyện.
* **[requirements.txt](requirements.txt)**: Ghi chú tách riêng các thư viện tùy chọn (`kagglehub` cho Colab, `python-docx`, `latex2mathml`, `lxml` cho script xuất báo cáo Word).
* **[docs/EXPERIMENT_MANIFEST.md](docs/EXPERIMENT_MANIFEST.md)** *(tạo mới)*: Bảng đối chiếu metadata của cả 4 checkpoint `.pth` (đã xác minh `load_state_dict(..., strict=True)`) và truy nguyên từng bảng kết quả trong `docs/`.

---

## 3. Những phần KHÔNG thay đổi
* Toàn bộ 4 file trọng số `.pth` trong `models/weights/` và kết quả/biểu đồ gốc trong `docs/` giữ nguyên.
* `models/cnn_model.py`, `models/gradcam.py`, `models/unet_model.py`, `scripts/dataset.py`, `scripts/baseline_classical.py`, `scripts/error_and_robustness.py`, `train_colab.ipynb`, `ablation_colab.ipynb` giữ nguyên.

---

## 4. Hướng dẫn nhanh cho thành viên nhóm sau khi `git pull`

1. Cài/cập nhật thư viện (yêu cầu Python `>= 3.9`):
   ```powershell
   pip install -r requirements.txt
   ```
2. Chạy Web Demo (tự động bật sẵn chế độ Preprocess với `BrainTumorCNN_Preprocess.pth`, bỏ tick để so sánh với `best_brain_tumor_cnn.pth` Raw):
   ```powershell
   python -m uvicorn app.main:app --port 8000
   ```
   Mở trình duyệt tại `http://127.0.0.1:8000` (nếu mở tab cũ thì bấm `Ctrl + F5`).
3. Kiểm thử pipeline train nhanh không cần dataset thật (an toàn, không ghi đè weights):
   ```powershell
   python -m scripts.train --smoke_test --epochs 2
   ```
