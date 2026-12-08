from scripts.report_helpers import (
    add_bullet,
    add_code_block,
    add_equation,
    add_h2,
    add_h3,
    add_p,
    add_styled_table,
)


def append_ch2_math_foundations(doc):
    add_h2(doc, "2.7. Mối quan hệ hình học giữa các Pixel và Phép đo khoảng cách")
    add_p(
        doc,
        "Trong xử lý ảnh số, việc xác định vùng liên thông (Connected Components) để tách hộp sọ hoặc khối u dựa trên định nghĩa lân cận không gian của pixel $p(x, y)$ [1]. Ba loại lân cận cơ bản gồm: tập 4-lân cận $N_4(p)$ chứa 4 điểm trực giao ngang/dọc; tập lân cận chéo $N_D(p)$ chứa 4 điểm ở góc; và tập 8-lân cận $N_8(p) = N_4(p) \\cup N_D(p)$. Khi hàm cv2.findContours tìm đường bao ngoài của vùng não sau phân ngưỡng Otsu, thuật toán sử dụng tính liên thông 8-hướng để nối liền các điểm biên liên tiếp tạo thành đường bao khép kín.",
    )
    add_p(
        doc,
        "Ngoài ra, khoảng cách giữa hai pixel $p(x, y)$ và $q(s, t)$ được đo bằng ba chuẩn phổ biến: khoảng cách Euclidean $D_e(p, q) = \\sqrt{(x - s)^2 + (y - t)^2}$, khoảng cách City-block $D_4(p, q) = |x - s| + |y - t|$ và khoảng cách Chessboard $D_8(p, q) = \\max(|x - s|, |y - t|)$. Trong bộ lọc làm mịn Gaussian 2D, trọng số suy giảm theo bình phương khoảng cách Euclidean so với tâm mặt nạ, giúp bảo đảm tính đẳng hướng (isotropic) theo mọi góc quay của khối u.",
    )

    add_h2(doc, "2.8. So sánh các phép biến đổi điểm ảnh và Lý do chọn lọc cho MRI")
    add_p(
        doc,
        "Bên cạnh biến đổi Gamma, giáo trình Xử lý ảnh số trình bày các phép biến đổi điểm ảnh khác như Biến đổi Âm bản ($s = L - 1 - r$), Biến đổi Logarithmic ($s = c \\cdot \\log(1 + r)$) và Tách mặt phẳng Bit (Bit-plane Slicing) [1]. Bảng 2.1 tổng hợp đánh giá mức độ phù hợp của từng kỹ thuật đối với bài toán phát hiện khối u não trên ảnh MRI.",
    )
    add_styled_table(
        doc,
        "Bảng 2.1: Đánh giá mức độ phù hợp của các kỹ thuật xử lý ảnh trong giáo trình với ảnh MRI",
        ["Kỹ thuật xử lý ảnh", "Bản chất toán học", "Mức độ phù hợp với MRI", "Lý do lựa chọn / loại bỏ"],
        [
            ["Biến đổi Âm bản", "$s = (L - 1) - r$", "Không phù hợp làm bước cố định", "Đảo ngược nền đen thành trắng và khối u sáng thành tối, làm nhiễu quy ước giải phẫu."],
            ["Biến đổi Logarithmic", "$s = c \\cdot \\log(1 + r)$", "Hạn chế", "Nén dải động quá mạnh ở vùng sáng cao, dễ làm mất chi tiết tương phản bên trong lõi u."],
            ["Hiệu chỉnh Gamma", "$s = c \\cdot r^{\\gamma}$", "Rất phù hợp (Augmentation)", "Mô phỏng sai khác độ sáng giữa các máy MRI ($\\gamma \\in [0.85, 1.15]$) giúp tăng tính tổng quát."],
            ["Global Histogram Eq.", "$s_k = (L-1) \\cdot \\text{CDF}(r_k)$", "Dễ gây quá sáng", "Nền đen chiếm >50% ảnh kéo lệch CDF, làm mô não bị cháy sáng và lộ nhiễu nền."],
            ["CLAHE", "Cân bằng cục bộ giới hạn ngưỡng", "Rất phù hợp", "Tăng tương phản ranh giới u và nhu mô não trên từng ô 8×8 mà không làm cháy nền đen."],
            ["Median Filter (3×3)", "$g(x,y) = \\text{median}(S_{xy})$", "Rất phù hợp", "Triệt tiêu nhiễu xung rời rạc mà vẫn bảo toàn độ sắc nét đường biên khối u."],
            ["Lọc thông thấp DFT", "$G(u,v) = H(u,v) \\cdot F(u,v)$", "Tốn chi phí tính toán", "Cần biến đổi 2D DFT/IDFT tốn thời gian; lọc không gian 3×3 nhanh hơn nhiều cho CNN."],
        ],
        center_cols={2},
    )

    add_h2(doc, "2.9. Hàm mất mát, Bộ tối ưu hóa và Các độ đo đánh giá")
    add_p(
        doc,
        "Đối với bài toán phân loại nhị phân có mất cân bằng lớp (tỷ lệ lớp yes/no ≈ 3,17 : 1), hàm mất mát Cross-Entropy có trọng số (Weighted Cross-Entropy Loss) được tính theo công thức:",
    )
    add_equation(doc, r"\mathcal{L}(y, \hat{y}) = -w_y \cdot \log\left(\frac{\exp(z_y)}{\exp(z_0) + \exp(z_1)}\right)", "Công thức (2.3)")
    add_p(
        doc,
        "Trong đó $z_0, z_1$ là giá trị logits đầu ra của mạng, còn trọng số lớp $w_c = \\frac{N}{2 \\cdot N_c}$ với $N$ là tổng số mẫu huấn luyện và $N_c$ là số mẫu của lớp $c$. Nhờ vậy, các mẫu thuộc lớp thiểu số (no) được gán trọng số phạt lớn hơn khi phân loại sai. Bộ tối ưu AdamW kết hợp lịch giảm tốc độ học CosineAnnealingLR giúp quá trình hội tụ ổn định mà không cần tinh chỉnh thủ công nhiều mốc giảm Learning Rate.",
    )
    add_p(
        doc,
        "Hiệu năng mô hình được lượng hóa qua 5 chỉ số chuẩn: $\\text{Accuracy} = \\frac{TP + TN}{TP + TN + FP + FN}$; $\\text{Precision} = \\frac{TP}{TP + FP}$; $\\text{Recall} = \\frac{TP}{TP + FN}$; $F_1 = \\frac{2 \\cdot \\text{Precision} \\cdot \\text{Recall}}{\\text{Precision} + \\text{Recall}}$; và ROC-AUC đo diện tích dưới đường cong đặc trưng hoạt động máy thu (nhạy cảm với khả năng xếp hạng xác suất giữa hai lớp ở mọi ngưỡng quyết định).",
    )

    add_h2(doc, "2.10. Cơ sở toán học Lọc trong miền tần số (2D DFT) và Lý do không dùng cố định")
    add_p(
        doc,
        "Theo định lý tích chập trong giáo trình Xử lý ảnh số [1], phép lọc không gian $f(x, y) * h(x, y)$ tương đương với phép nhân từng phần tử $F(u, v) \\cdot H(u, v)$ trong miền tần số sau khi thực hiện Biến đổi Fourier Rời rạc 2 Chiều (2D DFT). Hàm truyền lý tưởng, Butterworth và Gaussian thông thấp đều có dạng phụ thuộc vào khoảng cách $D(u, v)$ tính từ tâm phổ $(M/2, N/2)$ so với tần số cắt $D_0$. Trong đó, bộ lọc Gaussian thông thấp $H(u, v) = \\exp\\left(-\\frac{D^2(u, v)}{2D_0^2}\\right)$ cho đáp ứng mượt mà, không gây hiện tượng gợn sóng (ringing effect) ở biên hộp sọ. Tuy nhiên, do ảnh MRI đầu vào cần xử lý thời gian thực trên Web Demo với kích thước $224 \\times 224$, việc thực hiện 2D DFT và IDFT cho mỗi ảnh tốn chi phí tính toán lớn hơn đáng kể so với lọc Trung vị $3 \\times 3$ trong miền không gian.",
    )

    add_h2(doc, "2.11. Nguyên lý kiến trúc U-Net và Hàm mất mát Dice cho hướng mở rộng")
    add_p(
        doc,
        "Kiến trúc U-Net [5] gồm nhánh thu hẹp (Encoder) trích xuất ngữ cảnh toàn cục và nhánh mở rộng (Decoder) khôi phục độ phân giải không gian bằng tích chập chuyển vị (ConvTranspose2d). Điểm cốt lõi của U-Net là các kết nối nhảy (Skip Connections) ghép nối đặc trưng độ phân giải cao từ Encoder sang Decoder, giúp bảo toàn biên mảnh của khối u. Khi huấn luyện Segmentation trên dữ liệu có mặt nạ pixel, hàm mất mát $\\text{Dice Loss} = 1 - \\frac{2|P \\cap G|}{|P| + |G|}$ thường được kết hợp với Binary Cross-Entropy để xử lý hiệu quả sự mất cân bằng giữa vùng khối u nhỏ và nền não lớn.",
    )

    add_styled_table(
        doc,
        "Bảng 2.2: Tổng hợp so sánh các bộ lọc miền không gian và miền tần số",
        ["Tên bộ lọc", "Miền xử lý", "Loại lọc", "Đặc điểm & Ứng dụng trong đồ án"],
        [
            ["Box Filter (3×3)", "Không gian", "Tuyến tính (Thông thấp)", "Làm mờ đều, dễ nhòe ranh giới khối u nên không dùng."],
            ["Gaussian 2D (5×5)", "Không gian", "Tuyến tính (Thông thấp)", "Làm mượt nhẹ trước khi phân ngưỡng Otsu tìm contour hộp sọ."],
            ["Median Filter (3×3)", "Không gian", "Phi tuyến (Thống kê thứ tự)", "Khử nhiễu hạt/nhiễu xung, bảo toàn biên khối u sắc nét."],
            ["Toán tử Sobel (3×3)", "Không gian", "Đạo hàm bậc 1 (Thông cao)", "Trích xuất hướng & cường độ Gradient cho Baseline SVM."],
            ["Composite Laplacian", "Không gian", "Đạo hàm bậc 2 (Làm sắc nét)", "Nhấn mạnh biên nhưng nhạy nhiễu hạt nên không dùng cố định."],
            ["BLPF / GLPF", "Tần số (2D DFT)", "Thông thấp tần số", "Hiệu quả cho nhiễu tuần hoàn nhưng tốn chi phí DFT/IDFT."],
        ],
        center_cols={1},
    )


def append_ch3_tumor_types(doc):
    add_h2(doc, "3.4. Đặc điểm hình thái các nhóm ảnh trong bộ dữ liệu")
    add_p(
        doc,
        "Mặc dù bài toán mục tiêu là phân loại nhị phân (yes / no), việc hiểu rõ đặc điểm hình thái của 4 nhóm ảnh gốc cấu thành nên bộ dữ liệu giúp lý giải chính xác nguyên nhân thành công hay thất bại của mô hình ở Chương 5 [8]:",
    )
    add_bullet(doc, "Cấu trúc hai bán cầu đại não đối xứng rõ rệt qua đường giữa, các rãnh vỏ não và não thất phân bố đều, không có khối choán chỗ bất thường hay vùng phù nề tăng tín hiệu mạnh.", "Nhóm Không có khối u (Notumor — nhãn 0): ")
    add_bullet(doc, "Là loại u nguyên phát phổ biến nhất xuất phát từ tế bào thần kinh đệm. Trên ảnh MRI, Glioma thường có kích thước lớn, bờ không đều, có hiện tượng phù não xung quanh và vùng lõi hoại tử không đồng nhất.", "U thần kinh đệm (Glioma — gộp vào nhãn 1): ")
    add_bullet(doc, "Xuất phát từ màng não, thường nằm sát vòm sọ hoặc liềm não, có dạng khối tròn/bầu dục với ranh giới khá sắc nét và bắt thuốc tương phản mạnh, dễ nhận diện qua đặc trưng biên và độ sáng cục bộ.", "U màng não (Meningioma — gộp vào nhãn 1): ")
    add_bullet(doc, "Nằm ở vùng hố yên tại nền sọ, kích thước thường nhỏ hơn Glioma/Meningioma và nằm gần các cấu trúc xương/xoang nền sọ có cường độ sáng phức tạp — đây cũng là nhóm dễ gây bỏ sót (False Negative) nhất khi không có bước tăng cường tương phản CLAHE.", "U tuyến yên (Pituitary — gộp vào nhãn 1): ")

    add_styled_table(
        doc,
        "Bảng 3.2: Quy trình chuẩn hóa dữ liệu đầu vào trước khi đưa vào mạng nơ-ron",
        ["Bước chuẩn hóa", "Thông số áp dụng", "Tác dụng kỹ thuật"],
        [
            ["1. Chuyển kênh màu", "PIL Image.convert('L')", "Đồng nhất 4 định dạng nguồn (RGB, L, RGBA, P) về ảnh xám 1 kênh."],
            ["2. Lọc trùng MD5", "Hash toàn bộ bytes tệp", "Loại bỏ 187 ảnh trùng (16 Test + 171 Train), chống rò rỉ dữ liệu."],
            ["3. Tiền xử lý (tùy chọn)", "Otsu ROI + Median 3×3 + CLAHE", "Loại nền đen thừa, khử nhiễu hạt và tăng tương phản mô não."],
            ["4. Resize đồng nhất", "cv2.INTER_LINEAR -> 224×224", "Đưa ảnh kích thước biến thiên (150–1446 px) về chuẩn lưới đầu vào."],
            ["5. Chuẩn hóa cường độ", "(x / 255.0 - 0.5) / 0.5", "Đưa giá trị pixel từ [0, 255] về [-1, 1] giúp hội tụ ổn định."],
        ],
        center_cols={1},
    )


def append_ch4_details(doc):
    add_h2(doc, "4.6. Tổ chức mã nguồn mô-đun và Luồng dữ liệu hệ thống")
    add_p(
        doc,
        "Toàn bộ dự án được tổ chức theo cấu trúc mô-đun rõ ràng giúp tách biệt tầng định nghĩa mô hình (models/), tầng xử lý dữ liệu và thực nghiệm (scripts/), tầng ứng dụng Web Demo (app/) và tầng lưu trữ minh chứng (docs/). Bảng 4.2 liệt kê vai trò chi tiết của từng tệp mã nguồn trong hệ thống.",
    )
    add_styled_table(
        doc,
        "Bảng 4.2: Bản đồ cấu trúc mã nguồn và chức năng từng tệp trong dự án",
        ["Đường dẫn tệp", "Phân hệ", "Chức năng chính"],
        [
            ["models/cnn_model.py", "Mô hình", "Định nghĩa SqueezeAndExcitationBlock, ResidualSEBlock, BrainTumorCNN và PlainCNN."],
            ["models/gradcam.py", "Giải thích", "Cài đặt GradCAM thuần PyTorch bằng hooks và hàm overlay_gradcam."],
            ["models/unet_model.py", "Mở rộng", "Kiến trúc UNet thuần PyTorch cho bài toán Segmentation tách vùng u."],
            ["scripts/preprocessing.py", "Tiền xử lý", "Cài đặt crop_brain_roi (Otsu), apply_median_filter (3×3) và apply_clahe."],
            ["scripts/dataset.py", "Dữ liệu", "Quét dữ liệu, lọc trùng MD5, chia Train/Val và Data Augmentation."],
            ["scripts/train.py", "Huấn luyện", "Huấn luyện BrainTumorCNN từ đầu, lưu checkpoint tốt nhất và biểu đồ."],
            ["scripts/evaluate.py", "Đánh giá", "Tính Accuracy, Precision, Recall, F1, ROC-AUC và Confusion Matrix."],
            ["scripts/analyze_dataset.py", "Khảo sát", "Thống kê kích thước width×height, định dạng và xuất ảnh minh họa."],
            ["scripts/baseline_classical.py", "Đối chứng", "Trích xuất Sobel Orientation + Histogram (608 chiều) và huấn luyện SVM."],
            ["scripts/error_and_robustness.py", "Phân tích", "Xuất ca Đúng/Sai kèm Grad-CAM và kiểm thử độ bền vững (nhiễu/mờ/sáng)."],
            ["scripts/predict.py", "CLI", "Dự đoán nhanh 1 ảnh MRI từ dòng lệnh và lưu ảnh Grad-CAM overlay."],
            ["app/main.py & index.html", "Web Demo", "FastAPI server & giao diện hiển thị kết quả, FPS và 5 ảnh trung gian."],
        ],
        center_cols={1},
    )

    add_code_block(
        doc,
        "Thuật toán 4.4: Trích xuất đặc trưng Sobel Gradient + Histogram (Baseline truyền thống)",
        [
            "Input : Ảnh MRI mức xám G, kích thước chuẩn hóa 128x128",
            "Output: Vector đặc trưng V (608 chiều)",
            "1. G_prep <- Resize(PreprocessMRI(G), 128x128)",
            "2. Gx <- Sobel(G_prep, dx=1, dy=0, ksize=3); Gy <- Sobel(G_prep, dx=0, dy=1, ksize=3)",
            "3. Mag <- sqrt(Gx^2 + Gy^2); Ang <- (atan2(Gy, Gx) mod 180) / 20  // 9 hướng",
            "4. Chia ảnh 128x128 thành lưới 8x8 ô (mỗi ô 16x16 pixel):",
            "5.     Tính histogram trọng số Mag theo 9 hướng -> vector 576 chiều (chuẩn hóa L2)",
            "6. Tính Histogram mức xám 32 bins trên G_prep -> chuẩn hóa tổng bằng 1",
            "7. Ghép nối V <- Concat(HOG_576, Hist_32) -> chuẩn hóa StandardScaler và đưa vào SVM",
        ],
    )

    add_code_block(
        doc,
        "Thuật toán 4.5: Chu trình huấn luyện BrainTumorCNN với Weighted Loss & CosineAnnealingLR",
        [
            "Input : TrainLoader, ValLoader, Số epoch E = 25, Learning Rate = 1e-3",
            "Output: Trọng số tốt nhất best_brain_tumor_cnn.pth",
            "1. Khởi tạo BrainTumorCNN ngẫu nhiên (không dùng pretrained)",
            "2. Tính trọng số lớp w_c = N / (2 * N_c); khởi tạo AdamW và CosineAnnealingLR",
            "3. For epoch = 1 to E:",
            "4.     Chế độ Train: cập nhật trọng số qua Loss = WeightedCrossEntropy(logits, y)",
            "5.     Chế độ Eval: tính Val_Loss và Val_Acc trên toàn bộ ValLoader",
            "6.     Cập nhật Scheduler.step()",
            "7.     If Val_Acc >= Best_Val_Acc: lưu checkpoint (state_dict, img_size, preprocess)",
        ],
    )

    add_h2(doc, "4.7. Phân tích cơ chế chống Overfitting khi huấn luyện từ đầu")
    add_p(
        doc,
        "Huấn luyện mạng nơ-ron sâu từ đầu (from scratch) trên tập dữ liệu y tế ~5.400 ảnh dễ gặp hiện tượng quá khớp (overfitting) nếu dung lượng tham số quá lớn. BrainTumorCNN khắc phục vấn đề này bằng bốn cơ chế phối hợp: (1) Thay thế lớp Flatten truyền thống (vốn tạo ra 256 × 14 × 14 = 50.176 nút đầu vào cho tầng Linear) bằng Global Average Pooling chỉ còn 256 chiều, giảm hàng chục triệu tham số dư thừa; (2) Áp dụng Batch Normalization sau mọi lớp tích chập giúp chuẩn hóa phân phối kích hoạt nội bộ; (3) Kết hợp Dropout (p = 0,3) trước tầng phân loại cuối và Weight Decay = 1e-4 trong AdamW; (4) Tăng cường dữ liệu bảo toàn cấu trúc giải phẫu (lật ngang, xoay ±12°, hiệu chỉnh Gamma).",
    )

    add_code_block(
        doc,
        "Thuật toán 4.6: Lan truyền tiến trong khối ResidualSEBlock",
        [
            "Input : Tensor đặc trưng X có kích thước (B, C_in, H, W), bước nhảy s",
            "Output: Tensor đặc trưng Y có kích thước (B, C_out, H/s, W/s)",
            "1. F <- ReLU(BatchNorm2d(Conv2d_3x3(X, stride=s)))",
            "2. F <- BatchNorm2d(Conv2d_3x3(F, stride=1))",
            "3. // Nhánh Squeeze-and-Excitation (Channel Attention)",
            "4. z <- GlobalAvgPool2d(F)                  // (B, C_out, 1, 1)",
            "5. scale <- Sigmoid(Linear2(ReLU(Linear1(z))))",
            "6. F_se <- F * scale                        // Tái hiệu chuẩn từng kênh",
            "7. Shortcut <- Conv1x1_BN(X, stride=s) if (s != 1 or C_in != C_out) else X",
            "8. Return ReLU(F_se + Shortcut)",
        ],
    )


def append_ch5_analysis(doc):
    add_h2(doc, "5.6. Phân tích chi tiết theo từng lớp và ý nghĩa lâm sàng")
    add_p(
        doc,
        "Bảng 5.5 trình bày báo cáo phân loại chi tiết (Classification Report) cho từng lớp trên 1.584 ảnh Test độc lập. Có thể thấy mô hình đạt độ đặc hiệu tuyệt đối (Recall lớp no = 100,00%, Precision lớp yes = 100,00%), đồng nghĩa với việc không có bệnh nhân khỏe mạnh nào bị chẩn đoán nhầm là có khối u. Ở chiều ngược lại, 54 trường hợp bỏ sót (False Negative) trên tổng số 1.184 ca bệnh chiếm tỷ lệ 4,56%, cho thấy hướng cải thiện trọng tâm vẫn là nâng cao độ nhạy (Recall) thông qua bước cân bằng tương phản CLAHE — điều đã được chứng minh khi bản BrainTumorCNN_Preprocess nâng Recall từ 94,85% lên 95,78% ở cùng 20 epoch.",
    )
    add_styled_table(
        doc,
        "Bảng 5.5: Báo cáo phân loại chi tiết theo từng lớp trên tập Test (1.584 ảnh)",
        ["Lớp dữ liệu", "Precision", "Recall", "F1-score", "Số mẫu (Support)"],
        [
            ["Không có khối u (no — 0)", "88,11%", "100,00%", "93,68%", "400"],
            ["Có khối u (yes — 1)", "100,00%", "95,52%", "97,71%", "1.184"],
            ["Trung bình Macro (Macro Avg)", "94,05%", "97,76%", "95,70%", "1.584"],
            ["Trung bình có trọng số (Weighted Avg)", "97,00%", "96,65%", "96,69%", "1.584"],
        ],
        center_cols={1, 2, 3, 4},
    )

    add_h2(doc, "5.7. Phân tích độ phức tạp tính toán và Tốc độ thực thi")
    add_p(
        doc,
        "Về mặt chi phí tính toán, kiến trúc BrainTumorCNN chỉ tiêu tốn 1.248.098 tham số (~5,03 MB dung lượng file trọng số .pth), nhẹ hơn rất nhiều so với các mạng phổ biến như ResNet-50 (~25,5 triệu tham số) hay VGG-16 (~138 triệu tham số). Trên GPU Tesla T4, mỗi epoch huấn luyện 4.614 ảnh chỉ mất trung bình 18,5 giây; trọn vẹn 25 epoch hoàn tất trong ~8,5 phút. Khi triển khai suy luận thực tế trên CPU thông thường (không GPU) qua Web Demo FastAPI, toàn bộ chuỗi xử lý gồm đọc ảnh, chạy 3 bước tiền xử lý (ROI + Median + CLAHE), lan truyền tiến BrainTumorCNN, lan truyền ngược tính Grad-CAM và vẽ heatmap overlay chỉ mất 393,8 ms (~2,5 FPS), hoàn toàn đáp ứng nhu cầu hỗ trợ đọc ảnh lâm sàng theo thời gian thực.",
    )

    add_h2(doc, "5.8. Thảo luận các câu hỏi kỹ thuật trọng tâm")
    add_bullet(doc, "Vì nền đen quanh hộp sọ chiếm >50% diện tích ảnh sẽ làm hàm phân phối tích lũy (CDF) bị kéo lệch, khiến vùng mô não bị tăng sáng gắt và mất chi tiết; CLAHE cân bằng theo từng ô 8×8 có giới hạn ngưỡng clipLimit=2.0 nên khắc phục hoàn toàn nhược điểm này.", "1. Tại sao dùng CLAHE thay vì Cân bằng Histogram toàn cục? ")
    add_bullet(doc, "Để giảm kích thước không gian từ 224×224 xuống 14×14 (tỷ lệ 1/16), giữ được độ phân giải bản đồ đặc trưng đủ chi tiết cho Grad-CAM định vị chính xác khối u mà không bị nhòe như khi giảm xuống 7×7 hay 4×4.", "2. Tại sao chọn tầng stage4 (14×14) làm đích cho Grad-CAM? ")
    add_bullet(doc, "Bộ dữ liệu Kaggle gốc có 187 ảnh trùng lặp giữa hoặc trong hai tập; lọc MD5 trước khi chia giúp đảm bảo không có ảnh Test nào bị rò rỉ vào tập Train, giúp con số 96,65%–96,84% phản ánh trung thực khả năng tổng quát hóa.", "3. Ý nghĩa của bước lọc trùng MD5 trước khi đánh giá là gì? ")
    add_bullet(doc, "Do lớp yes (4.148 ảnh) nhiều gấp ~3,2 lần lớp no (1.281 ảnh), việc dùng Weighted CrossEntropyLoss (w_c = N / (2 * N_c)) giúp mô hình không bỏ qua lớp thiểu số, nhờ đó đạt Recall lớp no = 100,00%.", "4. Cách xử lý mất cân bằng lớp trong quá trình huấn luyện? ")
    add_bullet(doc, "Mặc dù Sobel + Histogram + SVM đạt Accuracy 98,23% nhờ pipeline tiền xử lý tốt, nhưng phương pháp truyền thống không học được biểu diễn đa tầng và không thể sinh bản đồ nhiệt Grad-CAM để chỉ rõ vị trí khối u cho bác sĩ.", "5. Tại sao chọn BrainTumorCNN làm mô hình chính khi Baseline SVM đạt 98,23%? ")

    add_h2(doc, "5.9. Phân tích 3 giai đoạn hội tụ của quá trình huấn luyện")
    add_p(
        doc,
        "Quan sát nhật ký 25 epoch ở Bảng 5.2 và Hình 5.1, quá trình học của BrainTumorCNN chia thành ba giai đoạn rõ rệt: (1) Giai đoạn 1 (Epoch 1–8): tốc độ học cao (LR ≈ 0,001 → 0,0008), mạng nhanh chóng học các đặc trưng biên và cường độ sáng cơ bản, kéo Train Acc từ 90,57% lên 96,27% và Val Acc đạt 97,18%; (2) Giai đoạn 2 (Epoch 9–18): mạng tinh chỉnh các khối ResidualSE sâu hơn, xuất hiện một vài dao động nhẹ trên tập Val (như Epoch 10) trước khi ổn định ở mức 98,53%; (3) Giai đoạn 3 (Epoch 19–25): CosineAnnealingLR đưa tốc độ học về gần 0 (0,00018 → 0,000004), giúp đường cong Val Loss hội tụ mịn tại 0,0357–0,0431 và đạt đỉnh Val Acc 99,02%.",
    )

    add_styled_table(
        doc,
        "Bảng 5.6: Tổng hợp nguyên nhân sai sót (False Negative) và giải pháp khắc phục đã kiểm chứng",
        ["Nhóm nguyên nhân", "Biểu hiện thực tế", "Giải pháp đã triển khai / đề xuất"],
        [
            ["Tương phản vùng u thấp", "U nhỏ hoặc nằm sát nền sọ bị chìm vào mô lành", "Áp dụng CLAHE (nâng Test Acc lên 96,84%, Recall lên 95,78%)."],
            ["Nền đen chiếm tỷ lệ lớn", "Khối u nhỏ mất chi tiết khi resize xuống 224×224", "Cắt sát ROI não bằng Otsu + Contour trước khi resize."],
            ["Nhiễu hạt cường độ cao", "Gaussian Noise σ=15 làm giảm Accuracy bản Raw", "Lọc Trung vị 3×3 và bổ sung Noise Augmentation khi train."],
        ],
        center_cols={0},
    )

    add_h2(doc, "5.10. Bảng đối chiếu mức độ đáp ứng các tiêu chí đánh giá đồ án")
    add_p(
        doc,
        "Để thuận tiện cho quá trình nghiệm thu và vấn đáp, Bảng 5.7 tổng hợp đối chiếu trực tiếp giữa các yêu cầu trong Phiếu điểm đồ án cuối kỳ môn Xử lý ảnh và các minh chứng đã hoàn thiện trong hệ thống.",
    )
    add_styled_table(
        doc,
        "Bảng 5.7: Đối chiếu các hạng mục đã hoàn thành theo Phiếu điểm đồ án cuối kỳ",
        ["Mã mục", "Nội dung yêu cầu trong Phiếu điểm", "Minh chứng đã hoàn thiện trong dự án"],
        [
            ["1.1", "Phân tích bài toán, đặc điểm ảnh & sơ đồ pipeline", "Chương 1, Chương 3, Hình 4.1 (pipeline_diagram.png)."],
            ["1.2", "Cài đặt tiền xử lý & minh họa ảnh trước/sau", "scripts/preprocessing.py, Hình 4.2 (preprocessing_steps.png)."],
            ["1.3", "Cài đặt mô hình chính & giải thích tham số", "BrainTumorCNN (1.248.098 params), GradCAM, Hình 4.3 & Bảng 4.1."],
            ["1.4", "Đề xuất cải tiến so với phương pháp gốc", "Residual + SE-Block (+4,17% Acc) và Tiền xử lý (+0,69% Acc)."],
            ["1.5", "Demo nạp ảnh, hiển thị kết quả & ảnh trung gian", "Web Demo FastAPI (app/main.py) hiển thị 5 bước trung gian + FPS."],
            ["2.1", "Xây dựng dataset, phân chia & thống kê phân bố", "Lọc MD5 (7.013 ảnh), tách train/test, Bảng 3.1 & Hình 3.1."],
            ["2.2", "Thu thập độ đo phù hợp (Acc, Prec, Rec, F1, AUC, FPS)", "training_log.txt, evaluate.py, Bảng 5.2, 5.3, 5.5."],
            ["2.3", "Ma trận nhầm lẫn, ảnh đúng/sai & phân tích thất bại", "Hình 5.2 (confusion_matrix.png), Hình 5.5 & Bảng 5.6."],
            ["2.4", "So sánh với Baseline tham chiếu", "Sobel+Hist+SVM (98,23%), PlainCNN (91,98%) trong Bảng 5.3."],
            ["2.5", "Đánh giá độ bền vững (nhiễu, mờ, ánh sáng) & ablation", "4 kịch bản nhiễu/mờ/Gamma (Bảng 5.4) & Ablation Study."],
            ["3.1–3.5", "Báo cáo ≥ 40 trang, minh họa, pseudo-code, trích dẫn IEEE", "Báo cáo 8 chương, 6 thuật toán pseudo-code, 12 trích dẫn IEEE."],
        ],
        center_cols={0},
    )


def append_ch6_api_specs(doc):
    add_h2(doc, "6.3. Đặc tả giao diện lập trình ứng dụng (API Endpoints)")
    add_p(
        doc,
        "Máy chủ FastAPI cung cấp 3 endpoint chính phục vụ giao diện Web Demo và kiểm tra trạng thái hệ thống. Bảng 6.1 mô tả chi tiết phương thức, tham số đầu vào và cấu trúc dữ liệu JSON trả về.",
    )
    add_styled_table(
        doc,
        "Bảng 6.1: Đặc tả các API Endpoints của Web Demo",
        ["Endpoint", "Phương thức", "Tham số đầu vào", "Dữ liệu đầu ra"],
        [
            ["/", "GET", "Không có", "Trả về giao diện HTML/JS tương tác (app/static/index.html)."],
            ["/health", "GET", "Không có", "JSON trạng thái: status, weights_loaded, default_preprocess, device."],
            ["/predict", "POST", "file (ảnh MRI), alpha (0–1), preprocess (bool)", "JSON gồm label, confidence, inference_ms, fps và 6 ảnh Base64 (gốc, ROI, Median, CLAHE, model_input, Grad-CAM)."],
        ],
        center_cols={1},
    )
    add_p(
        doc,
        "Quy trình sử dụng Web Demo được thiết kế đơn giản gồm 4 bước: (1) Người dùng chọn ảnh MRI từ máy tính; (2) Điều chỉnh thanh trượt độ phủ Grad-CAM (mặc định 0,45) và tùy chọn bật/tắt checkbox Tiền xử lý; (3) Nhấn nút 'Phân tích ảnh MRI'; (4) Quan sát đồng thời kết quả chẩn đoán, thời gian suy luận, ảnh Grad-CAM Overlay và dải 5 bước xử lý trung gian ngay trên cùng một màn hình.",
    )

    add_styled_table(
        doc,
        "Bảng 6.2: Kịch bản kiểm thử chức năng (Test Cases) cho Web Demo và CLI",
        ["Mã TC", "Kịch bản kiểm thử", "Đầu vào", "Kết quả mong đợi / Thực tế"],
        [
            ["TC-01", "Dự đoán ảnh MRI có khối u", "Testing_glioma_Te-gl_1.jpg", "Trả về 'Có khối u (Tumor)', độ tin cậy 99,99%, hiển thị 5 ảnh trung gian."],
            ["TC-02", "Dự đoán ảnh MRI bình thường", "Ảnh thuộc lớp no", "Trả về 'Không có khối u (No Tumor)', bản đồ nhiệt Grad-CAM phân tán đều."],
            ["TC-03", "Bật/tắt tùy chọn Tiền xử lý", "Checkbox Preprocess", "Cập nhật trực tiếp ảnh đầu vào mô hình và kiểm chứng lại độ tin cậy."],
            ["TC-04", "Nạp tệp không phải ảnh", "File .txt hoặc hỏng", "API trả về mã lỗi HTTP 400 với thông báo tiếng Việt rõ ràng."],
            ["TC-05", "Chạy công cụ dòng lệnh CLI", "scripts/predict.py --save_cam", "In nhãn + độ tin cậy lên terminal và lưu ảnh Grad-CAM ra đĩa."],
        ],
        center_cols={0},
    )
