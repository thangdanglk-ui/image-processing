from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from scripts.report_helpers import (
    DOCS,
    add_bullet,
    add_chapter,
    add_equation,
    add_figure,
    add_h2,
    add_p,
    add_styled_table,
    setup_document,
)

OUT_DEFENSE = DOCS / "Van_Dap_Chi_Tiet_Tran_Dang_Thang_24110333.docx"


def build_front(doc):
    for text, size, bold, space in [
        ("TÀI LIỆU ÔN TẬP VẤN ĐÁP CÁ NHÂN (PHẦN 1 & PHẦN 2)", 16, True, 6),
        ("SINH VIÊN: TRẦN ĐĂNG THẮNG — MSSV: 24110333", 14, True, 14),
        ("Đề tài: Phát hiện khối u não trên ảnh MRI bằng CNN tự xây dựng & Grad-CAM", 13, False, 18),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)

    add_styled_table(
        doc,
        "DANH MỤC 5 NỘI DUNG TRẦN ĐĂNG THẮNG ĐẢM NHẬN VẤN ĐÁP",
        ["Mục", "Nội dung theo Phiếu điểm", "Điểm", "File mã nguồn / Minh chứng liên quan"],
        [
            ["1.3", "Cài đặt mô hình chính BrainTumorCNN & Grad-CAM, nguyên lý & tham số", "30", "models/cnn_model.py, models/gradcam.py, models/unet_model.py"],
            ["1.4", "Đề xuất & triển khai cải tiến so với phương pháp gốc", "20", "ResidualSEBlock, SqueezeAndExcitationBlock, ablation_colab.ipynb"],
            ["2.1", "Xây dựng bộ dữ liệu, lọc trùng MD5, chia train/val/test & thống kê lớp", "20", "scripts/dataset.py, scripts/analyze_dataset.py, class_distribution.png"],
            ["2.3", "Phân tích kết quả định lượng & định tính (Confusion Matrix, Đúng/Sai)", "20", "confusion_matrix.png, correct_vs_error_cases.png"],
            ["2.4", "So sánh với Baseline tham chiếu (Sobel+Hist+SVM & PlainCNN)", "20", "scripts/baseline_classical.py, ablation_results.csv, ablation_chart.png"],
        ],
        center_cols={0, 2},
    )


def build_item_1_3(doc):
    add_chapter(doc, "MỤC 1.3 (30 ĐIỂM): MÔ HÌNH CHÍNH BRAINTUMORCNN & GRAD-CAM")

    add_h2(doc, "1. Kịch bản trình bày mở đầu (1–2 phút)")
    add_p(
        doc,
        "Thưa thầy/cô, ở mục 1.3, em tự xây dựng hoàn toàn bằng thuần PyTorch từ đầu (không dùng trọng số pretrained ImageNet) kiến trúc mạng BrainTumorCNN với 1.248.098 tham số (~5,03 MB). Mạng gồm một khối Stem đưa ảnh xám $224 \\times 224$ xuống $112 \\times 112$, theo sau bởi 4 tầng ResidualSEBlock mở rộng số kênh $32 \\rightarrow 64 \\rightarrow 128 \\rightarrow 256$. Đặc biệt, ở tầng cuối stage4, kích thước không gian được giữ ở $14 \\times 14$ rồi đi qua Global Average Pooling (256 chiều), Dropout(0.3) và Linear(256, 2). Nhờ giữ stage4 ở $14 \\times 14$, thuật toán Grad-CAM do em tự cài đặt bằng Forward/Backward Hooks trong PyTorch có thể tính bản đồ nhiệt định vị chính xác vùng khối u trên ảnh MRI.",
    )

    add_h2(doc, "2. Nguyên lý, Công thức & Tham số quan trọng")
    add_p(
        doc,
        "1) Kiến trúc BrainTumorCNN (models/cnn_model.py): Mỗi tầng sử dụng 2 lớp tích chập $3 \\times 3$ kèm BatchNorm2d và ReLU. Hàm kích hoạt đầu ra tầng phân loại là logits 2 chiều $(z_0, z_1)$ tương ứng hai lớp no (không u) và yes (có u). Với ảnh đầu vào chuẩn hóa về $[-1, 1]$, tổng hệ số giảm độ phân giải không gian là $2^4 = 16$, nên $224 / 16 = 14$ tại đầu ra stage4.",
    )
    add_p(
        doc,
        "2) Cơ chế Grad-CAM (models/gradcam.py): Tại tầng đích stage4, Forward Hook lưu bản đồ đặc trưng $A^k \\in \\mathbb{R}^{14 \\times 14}$ (với $k = 1..256$) và Full Backward Hook lưu gradient $\\frac{\\partial y^c}{\\partial A^k}$ của điểm số lớp dự đoán $c$. Trọng số tầm quan trọng của kênh $k$ và bản đồ nhiệt được tính theo công thức:",
    )
    add_equation(doc, r"\alpha_k^c = \frac{1}{14 \times 14} \sum_{i=1}^{14} \sum_{j=1}^{14} \frac{\partial y^c}{\partial A_{ij}^k} \quad ; \quad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k=1}^{256} \alpha_k^c A^k\right)", "Công thức (1.3)")
    add_p(
        doc,
        "Sau đó bản đồ nhiệt $L_{\\text{Grad-CAM}}^c$ được chuẩn hóa Min-Max về $[0, 1]$, nội suy Bicubic lên $224 \\times 224$, tô bảng màu JET và trộn với ảnh MRI gốc theo công thức: $I_{\\text{out}} = (1 - \\alpha) I_{\\text{MRI}} + \\alpha I_{\\text{heatmap}}$ (mặc định $\\alpha = 0.45$).",
    )
    add_figure(doc, DOCS / "cnn_architecture_diagram.png", "Hình 1.3: Kiến trúc BrainTumorCNN và nhánh hook Grad-CAM tại tầng stage4 (14×14).", width_in=6.0)

    add_h2(doc, "3. Bản đồ mở code trực tiếp khi vấn đáp")
    add_bullet(doc, "Lớp BrainTumorCNN (dòng 56–90): chỉ rõ self.stem, self.stage1..stage4, self.global_pool = nn.AdaptiveAvgPool2d(1), self.classifier.", "models/cnn_model.py: ")
    add_bullet(doc, "Lớp GradCAM (dòng 14–66): chỉ rõ register_forward_hook, register_full_backward_hook, hàm generate() tính weights và F.relu(cam).", "models/gradcam.py: ")
    add_bullet(doc, "Lớp UNet (dòng 24–54): kiến trúc mở rộng cho Segmentation đã thiết kế sẵn.", "models/unet_model.py: ")

    add_h2(doc, "4. Câu hỏi xoáy thường gặp & Trả lời mẫu")
    qas_13 = [
        ("Câu 1: Tại sao không dùng mạng Pretrained như ResNet-50 hay VGG-16 mà tự build từ đầu?", "Vì ảnh MRI là ảnh xám 1 kênh có cấu trúc giải phẫu não lặp lại, không cần 25,5–138 triệu tham số học trên ảnh màu tự nhiên ImageNet. BrainTumorCNN chỉ có 1,24 triệu tham số (~5,03 MB), nhẹ hơn 20–100 lần, chạy mượt trên CPU (2,5 FPS) mà vẫn đạt 96,65%–96,84% Accuracy."),
        ("Câu 2: Tại sao chọn tầng stage4 có kích thước 14×14 để gắn Grad-CAM?", "Nếu dùng tầng nông (112×112 hoặc 56×56), đặc trưng mới chỉ là cạnh/góc chưa mang ngữ nghĩa khối u. Nếu giảm xuống quá nhỏ (4×4 hoặc 2×2), bản đồ nhiệt khi nội suy lên 224×224 sẽ bị nhòe. Kích thước 14×14 ở stage4 là điểm cân bằng tối ưu giữa ngữ nghĩa sâu và độ sắc nét định vị."),
        ("Câu 3: Trong Grad-CAM, nếu bỏ hàm ReLU trước khi chuẩn hóa thì điều gì xảy ra?", "Giá trị âm đại diện cho các vùng làm giảm xác suất của lớp mục tiêu (ví dụ nền hoặc mô lành đối lập). Nếu không có ReLU, các vùng âm sẽ làm nhiễu thang chuẩn hóa Min-Max, khiến vùng khối u thực sự không nổi bật rõ."),
        ("Câu 4: Tại sao dùng Global Average Pooling (GAP) thay vì Flatten trước lớp Linear?", "Flatten biến tensor 256×14×14 thành 50.176 nút, tạo ra hơn 100.000 trọng số chỉ ở lớp cuối và rất dễ overfit trên tập y tế ~5.400 ảnh. GAP nén mỗi kênh thành 1 trung bình (còn 256 nút), giảm overfitting và gắn kết trực tiếp với cơ chế trọng số không gian của Grad-CAM."),
    ]
    for q, a in qas_13:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def build_item_1_4(doc):
    add_chapter(doc, "MỤC 1.4 (20 ĐIỂM): ĐỀ XUẤT VÀ TRIỂN KHAI CẢI TIẾN")

    add_h2(doc, "1. Kịch bản trình bày mở đầu (1–2 phút)")
    add_p(
        doc,
        "Thưa thầy/cô, so với mô hình CNN cơ sở chưa cải tiến (PlainCNN), nhóm em đề xuất hai hướng cải tiến chính: (1) Về mặt kiến trúc, em bổ sung kết nối dư (Residual Skip Connection) và khối chú ý kênh Squeeze-and-Excitation (SE-Block) tạo thành ResidualSEBlock; (2) Về mặt dữ liệu đầu vào, kết hợp pipeline tiền xử lý gồm Cắt ROI vùng não (Otsu) + Lọc Trung vị $3 \\times 3$ + CLAHE. Kết quả thực nghiệm trên cùng 20 epoch và 1.584 ảnh Test chứng minh: kiến trúc mới giúp tăng Accuracy từ 91,98% lên 96,15% (+4,17%), và khi kết hợp thêm tiền xử lý đạt 96,84% (+4,86%).",
    )

    add_h2(doc, "2. Nguyên lý, Công thức & Tham số hai cải tiến")
    add_p(
        doc,
        "1) Residual Skip Connection: Mỗi khối tính $y = \\text{ReLU}(\\text{SE}(F(x)) + \\text{Shortcut}(x))$. Khi bước nhảy stride = 2 hoặc đổi số kênh, nhánh Shortcut dùng Conv2d $1 \\times 1$ + BatchNorm2d để đồng bộ kích thước. Nhờ nhánh cộng trực tiếp, gradient không bị suy giảm khi lan truyền qua 4 tầng.",
    )
    add_p(
        doc,
        "2) Squeeze-and-Excitation (SE-Block, reduction = 8): Nén mỗi kênh thành 1 giá trị bằng AdaptiveAvgPool2d(1), sau đó qua 2 lớp Linear ($C \\rightarrow C/8 \\rightarrow C$) với ReLU và Sigmoid để tạo vector trọng số $s \\in (0, 1)^C$ nhân lại vào từng kênh. Với ảnh MRI, SE-Block tự động khuếch đại các kênh nhạy với vùng tăng sáng bất thường của khối u và giảm trọng số các kênh nhiễu nền.",
    )

    add_h2(doc, "3. Bản đồ mở code & Câu hỏi xoáy")
    add_bullet(doc, "Lớp SqueezeAndExcitationBlock (dòng 6–25) và ResidualSEBlock (dòng 28–53) đối chiếu với PlainCNN (dòng 94–124).", "models/cnn_model.py: ")
    add_bullet(doc, "Thực nghiệm chạy song song 3 cấu hình PlainCNN_Raw, BrainTumorCNN_Raw và BrainTumorCNN_Preprocess.", "ablation_colab.ipynb & docs/ablation/ablation_results.csv: ")

    qas_14 = [
        ("Câu 1: Làm sao bạn chứng minh được cải tiến thực sự có hiệu quả chứ không phải do ăn may?", "Em thiết kế thí nghiệm Ablation Study công bằng: giữ nguyên cùng bộ dữ liệu (4.614 Train / 815 Val / 1.584 Test), cùng seed=42, cùng 20 epoch, cùng AdamW và CosineAnnealingLR. Chỉ thay đổi đúng thành phần cải tiến thì Test Acc tăng từ 91,98% (PlainCNN) lên 96,15% (thêm Residual+SE) và 96,84% (thêm Preprocess)."),
        ("Câu 2: Tại sao chọn reduction=8 trong SE-Block mà không chọn 16 hay 2?", "Với số kênh từ 32 đến 256 (khá gọn), reduction=8 giúp tầng ẩn nén xuống 4 đến 32 nút — vừa đủ khả năng biểu diễn phi tuyến giữa các kênh mà chỉ tăng thêm ~65.000 tham số (từ 1,18 triệu lên 1,24 triệu)."),
        ("Câu 3: Có cải tiến nào về hàm mất mát hoặc lịch học không?", "Có ạ: em dùng Weighted Cross-Entropy ($w_c = N/(2N_c)$) để chống mất cân bằng lớp và CosineAnnealingLR để giảm mượt learning rate về gần 0 ở các epoch cuối, giúp Val Loss hội tụ ổn định tại 0,0357."),
    ]
    for q, a in qas_14:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def build_item_2_1(doc):
    add_chapter(doc, "MỤC 2.1 (20 ĐIỂM): XÂY DỰNG BỘ DỮ LIỆU & LỌC TRÙNG MD5")

    add_h2(doc, "1. Kịch bản trình bày mở đầu (1–2 phút)")
    add_p(
        doc,
        "Thưa thầy/cô, bộ dữ liệu sử dụng là Brain Tumor MRI Dataset của Masoud Nickparvar trên Kaggle (7.200 ảnh gốc: 5.600 Training, 1.600 Testing). Em ánh xạ lớp notumor về nhãn 0 (no) và gộp 3 loại u (glioma, meningioma, pituitary) về nhãn 1 (yes). Quan trọng nhất, em cài đặt bước lọc trùng mã băm MD5 quét tập Testing trước rồi mới lọc tập Training, qua đó loại bỏ 187 ảnh trùng lặp/rò rỉ (16 ở Test, 171 ở Train), giữ lại 7.013 ảnh sạch hoàn toàn độc lập: 4.614 Train, 815 Val và 1.584 Test.",
    )

    add_h2(doc, "2. Thống kê chi tiết & Quy trình chuẩn hóa")
    add_styled_table(
        doc,
        "Bảng 2.1: Thống kê bộ dữ liệu sau lọc trùng MD5",
        ["Tập dữ liệu", "Tổng ảnh", "no (0)", "yes (1)", "Kích thước gốc (width × height)", "Định dạng & Kênh gốc"],
        [
            ["Train + Val (85%/15%)", "5.429", "1.281", "4.148", "W: 150–1375 (TB 458,8) | H: 168–1446 (TB 462,2)", ".jpg (RGB: 3075, L: 2350, RGBA: 3, P: 1)"],
            ["Test độc lập", "1.584", "400", "1.184", "W: 150–1149 (TB 435,2) | H: 167–1019 (TB 438,1)", ".jpg (RGB: 875, L: 709)"],
        ],
        center_cols={1, 2, 3},
    )
    add_figure(doc, DOCS / "class_distribution.png", "Hình 2.1: Phân bố lớp dữ liệu Train+Val và Test độc lập.", width_in=5.2)

    add_h2(doc, "3. Bản đồ mở code & Câu hỏi xoáy")
    add_bullet(doc, "Hàm _file_md5(), collect_mri_samples(..., seen_hashes), split_train_val() và lớp BrainMRIDataset.", "scripts/dataset.py: ")
    add_bullet(doc, "Thống kê min/max/mean kích thước, định dạng, kênh màu và xuất class_distribution.png.", "scripts/analyze_dataset.py: ")

    qas_21 = [
        ("Câu 1: Tại sao phải quét MD5 trên tập Test trước rồi mới lọc tập Train?", "Để bảo toàn tối đa tập Test độc lập của tác giả Kaggle và đảm bảo nếu có bất kỳ ảnh nào trùng giữa Test và Train thì ảnh đó bị loại khỏi Train, tuyệt đối không để mô hình 'học tủ' ảnh Test (Data Leakage)."),
        ("Câu 2: Tại sao chuyển toàn bộ ảnh về 1 kênh xám (L) thay vì giữ 3 kênh RGB?", "Vì ảnh MRI bản chất là ảnh cường độ xám; trong bộ dữ liệu gốc có tới 2.350 ảnh Train và 709 ảnh Test vốn là ảnh 1 kênh L, các ảnh RGB còn lại thực chất chỉ nhân bản 3 kênh giống nhau. Chuyển về 1 kênh giúp đồng nhất đầu vào và giảm 3 lần tính toán ở lớp Conv đầu."),
        ("Câu 3: Tỷ lệ lớp yes/no đang lệch khoảng 3,17 : 1, bạn xử lý thế nào?", "Em dùng hai biện pháp: (1) Chia Train/Val bằng Stratified Split để giữ nguyên tỷ lệ lớp; (2) Tính trọng số nghịch đảo tần suất $w_c = \\frac{N}{2 N_c}$ đưa vào CrossEntropyLoss(weight=class_weights)."),
    ]
    for q, a in qas_21:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def build_item_2_3(doc):
    add_chapter(doc, "MỤC 2.3 (20 ĐIỂM): PHÂN TÍCH ĐỊNH LƯỢNG & ĐỊNH TÍNH (ĐÚNG / SAI)")

    add_h2(doc, "1. Kịch bản trình bày mở đầu (1–2 phút)")
    add_p(
        doc,
        "Thưa thầy/cô, trên 1.584 ảnh Test độc lập, mô hình BrainTumorCNN đạt Accuracy 96,65%, Precision lớp có u đạt 100,00%, Recall đạt 95,52%, F1-score đạt 97,71% và ROC-AUC đạt 0,9966. Nhìn vào Ma trận nhầm lẫn, mô hình phân loại đúng tuyệt đối 400/400 ảnh bình thường (0 ca báo động giả False Positive), và đúng 1.130/1.184 ảnh có u, chỉ bỏ sót 54 ca (False Negative).",
    )

    add_h2(doc, "2. Minh họa Đúng/Sai & Phân tích 3 nguyên nhân thất bại")
    add_figure(doc, DOCS / "confusion_matrix.png", "Hình 2.3a: Ma trận nhầm lẫn trên 1.584 ảnh Test (TP=1130, TN=400, FP=0, FN=54).", width_in=4.2)
    add_figure(doc, DOCS / "correct_vs_error_cases.png", "Hình 2.3b: Đối chiếu trực quan các trường hợp dự đoán Đúng (TP, TN) và Sai (FN) kèm Grad-CAM.", width_in=5.0)
    add_p(
        doc,
        "Qua kiểm tra trực quan các ca False Negative trong correct_vs_error_cases.png, có 3 nguyên nhân chính dẫn đến bỏ sót: (1) Một số ca u tuyến yên (Pituitary) kích thước rất nhỏ nằm sát nền sọ có cường độ sáng gần giống cấu trúc xương/xoang xung quanh; (2) Sự chênh lệch độ sáng/tương phản giữa một số ảnh Testing với phân bố chủ đạo của Training; (3) Khi chưa bật tiền xử lý CLAHE, ranh giới khối u mờ bị hòa vào nhu mô não lành.",
    )

    add_h2(doc, "3. Bản đồ mở code & Câu hỏi xoáy")
    add_bullet(doc, "Hàm save_correct_vs_error() trích xuất TP, TN, FN, FP và vẽ Grad-CAM.", "scripts/error_and_robustness.py: ")

    qas_23 = [
        ("Câu 1: Trong chẩn đoán y tế, Precision 100% hay Recall cao quan trọng hơn?", "Recall (độ nhạy) cực kỳ quan trọng vì bỏ sót bệnh nhân có khối u (False Negative) nguy hiểm hơn báo động giả (False Positive). Đó là lý do em tiếp tục đề xuất bước tiền xử lý CLAHE + Crop ROI để kéo Recall tăng từ 94,85% lên 95,78% (ở cùng 20 epoch)."),
        ("Câu 2: Tại sao có một số ảnh mô hình đạt Precision 100% ở lớp yes?", "Vì đường cong quyết định của mô hình (khi ROC-AUC đạt 0,9966) phân tách rất tốt hai lớp và ưu tiên chắc chắn không đoán nhầm ảnh bình thường thành có u (400/400 ảnh no đều đúng). Nếu muốn tăng Recall hơn nữa, có thể hạ ngưỡng xác suất Softmax từ 0,5 xuống 0,35–0,40."),
        ("Câu 3: Nhìn vào ảnh sai (FN), Grad-CAM phản ứng thế nào?", "Ở các ca FN, vùng nhiệt Grad-CAM thường bị phân tán hoặc tập trung vào vùng mô sáng ở rìa hộp sọ thay vì khối u nhỏ ở trung tâm/nền sọ, điều này giải thích trực tiếp vì sao mạng đưa ra nhãn sai."),
    ]
    for q, a in qas_23:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def build_item_2_4(doc):
    add_chapter(doc, "MỤC 2.4 (20 ĐIỂM): SO SÁNH VỚI BASELINE THAM CHIẾU")

    add_h2(doc, "1. Kịch bản trình bày mở đầu (1–2 phút)")
    add_p(
        doc,
        "Thưa thầy/cô, ở mục 2.4, em thực hiện so sánh đối chứng trên cùng tập Test 1.584 ảnh giữa mô hình đề xuất với hai nhóm Baseline: (1) Baseline học sâu chưa cải tiến (PlainCNN) chỉ đạt 91,98% Accuracy; (2) Baseline xử lý ảnh truyền thống tự cài đặt bằng Sobel Gradient Orientation (lưới 8×8 ô, 9 hướng = 576 chiều) ghép Histogram mức xám (32 chiều) kết hợp bộ phân loại SVM nhân RBF đạt 98,23% Accuracy. Bảng 2.4 tổng hợp đầy đủ các chỉ số so sánh.",
    )

    add_styled_table(
        doc,
        "Bảng 2.4: So sánh mô hình đề xuất với Baseline truyền thống và PlainCNN",
        ["Mô hình / Cấu hình", "Tham số / Đặc trưng", "Test Acc", "Precision", "Recall", "F1-score", "ROC-AUC"],
        [
            ["PlainCNN (Raw, 20 ep)", "1.182.434 params", "91,98%", "100,00%", "89,27%", "94,33%", "0,9924"],
            ["BrainTumorCNN (Raw, 20 ep)", "1.248.098 params", "96,15%", "100,00%", "94,85%", "97,36%", "0,9964"],
            ["BrainTumorCNN (Raw, 25 ep)", "1.248.098 params", "96,65%", "100,00%", "95,52%", "97,71%", "0,9966"],
            ["BrainTumorCNN (Preprocess, 20 ep)", "1.248.098 params", "96,84%", "100,00%", "95,78%", "97,84%", "0,9935"],
            ["Classical Baseline (Sobel+Hist+SVM)", "608 chiều (Preprocess)", "98,23%", "99,91%", "97,72%", "98,80%", "0,9964"],
        ],
        center_cols={1, 2, 3, 4, 5, 6},
    )
    add_figure(doc, DOCS / "ablation" / "ablation_chart.png", "Hình 2.4: Biểu đồ đối chứng Ablation Study giữa PlainCNN và BrainTumorCNN.", width_in=5.4)

    add_h2(doc, "2. Bản đồ mở code & Câu hỏi xoáy")
    add_bullet(doc, "Hàm extract_classical_features() tính cv2.Sobel (g_x, g_y), chia lưới 8×8×9 kết hợp cv2.calcHist (32 bins) và huấn luyện SVC(kernel='rbf').", "scripts/baseline_classical.py: ")

    qas_24 = [
        ("Câu 1: Baseline SVM đạt 98,23% cao hơn BrainTumorCNN (96,84%), vậy tại sao vẫn dùng CNN làm mô hình chính?", "Thứ nhất, SVM đạt 98,23% nhờ pipeline tiền xử lý (ROI + Median + CLAHE) và vector 608 chiều được thiết kế thủ công. Thứ hai, SVM chỉ trả về nhãn 0/1, hoàn toàn KHÔNG có khả năng giải thích vùng nào trên ảnh là khối u. Ngược lại, BrainTumorCNN cung cấp bản đồ nhiệt Grad-CAM trực quan giúp bác sĩ kiểm chứng vị trí tổn thương, đồng thời dễ dàng mở rộng sang bài toán đa lớp hoặc Segmentation."),
        ("Câu 2: Tại sao PlainCNN đạt Val Acc 97,91% nhưng khi sang Test chỉ còn 91,98%?", "Vì PlainCNN thiếu Skip Connection và SE-Block nên dễ học vẹt các đặc trưng nhiễu riêng của tập Training/Validation, dẫn đến tụt gần 6% khi gặp tập Test độc lập. BrainTumorCNN khắc phục triệt để hiện tượng này (chênh lệch Val–Test nhỏ hơn nhiều)."),
        ("Câu 3: Tại sao không dùng cv2.HOGDescriptor có sẵn mà tự cài đặt Sobel Orientation Histogram?", "Vì OpenCV 5.0 trong môi trường dự án không hỗ trợ HOGDescriptor, đồng thời việc tự cài đặt bằng cv2.Sobel bám sát trực tiếp công thức đạo hàm bậc 1 và vector Gradient trong Chương 5 của giáo trình Xử lý ảnh số."),
    ]
    for q, a in qas_24:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def main():
    doc = setup_document()
    build_front(doc)
    build_item_1_3(doc)
    build_item_1_4(doc)
    build_item_2_1(doc)
    build_item_2_3(doc)
    build_item_2_4(doc)
    doc.save(OUT_DEFENSE)
    print(f"[Done] Đã tạo tài liệu vấn đáp riêng cho Trần Đăng Thắng tại: {OUT_DEFENSE}")


if __name__ == "__main__":
    main()
