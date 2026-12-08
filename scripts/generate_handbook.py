from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from scripts.report_helpers import (
    DOCS,
    add_bullet,
    add_chapter,
    add_code_block,
    add_equation,
    add_figure,
    add_h2,
    add_h3,
    add_p,
    add_styled_table,
    setup_document,
)

OUT_HANDBOOK = DOCS / "Cam_Nang_Kien_Thuc_Do_An_MRI.docx"


def build_front(doc):
    for text, size, bold, space in [
        ("TÀI LIỆU TỔNG QUAN HỌC THUẬT & ÔN TẬP VẤN ĐÁP", 16, True, 8),
        ("CẨM NANG KIẾN THỨC & CÔNG THỨC ĐỒ ÁN XỬ LÝ ẢNH SỐ", 15, True, 18),
        ("Đề tài: Phát hiện khối u não trên ảnh MRI bằng CNN tự xây dựng & Grad-CAM", 13, False, 24),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)

    add_p(
        doc,
        "Tài liệu này hệ thống hóa theo trình tự từ gốc đến ngọn toàn bộ các khái niệm, công thức toán học bên trong giáo trình Xử lý ảnh số (C:\\Users\\Admin\\Documents\\Image_Processing) lẫn các kỹ thuật hiện đại ngoài giáo trình được sử dụng trong đồ án, kèm bảng ánh xạ trực tiếp vào mã nguồn và bộ 10 câu hỏi vấn đáp trọng tâm.",
        bold_prefix="Mục đích tài liệu: ",
    )

    add_styled_table(
        doc,
        "LỘ TRÌNH HỌC TẬP 6 PHẦN",
        ["Phần", "Nội dung trọng tâm", "Phạm vi kiến thức"],
        [
            ["Phần 1", "Nền tảng Xử lý ảnh số (Pixel, Biến đổi sáng, Histogram, Lọc không gian & tần số)", "Trong giáo trình Image_Processing"],
            ["Phần 2", "Tiền xử lý nâng cao cho MRI (Otsu ROI, CLAHE, MD5 Dedup, Augmentation)", "Ngoài giáo trình (Ứng dụng thực tế)"],
            ["Phần 3", "Học máy cổ điển (Sobel+SVM) & Mạng CNN tự xây dựng (Residual + SE-Block)", "Ngoài giáo trình (Mô hình hóa)"],
            ["Phần 4", "Giải thích Grad-CAM, Độ đo đánh giá, Độ bền vững & Mở rộng U-Net", "Ngoài giáo trình (Đánh giá & Mở rộng)"],
            ["Phần 5", "Bảng ánh xạ Lý thuyết ↔ Mã nguồn thực tế trong dự án", "Liên kết code thực tế"],
            ["Phần 6", "Bộ 10 câu hỏi Vấn đáp & Gợi ý trả lời bảo vệ đồ án", "Chuẩn bị bảo vệ trước giảng viên"],
        ],
        center_cols={0},
    )


def build_part1(doc):
    add_chapter(doc, "PHẦN 1: NỀN TẢNG XỬ LÝ ẢNH SỐ (TRONG PHẠM VI GIÁO TRÌNH)")

    add_h2(doc, "1.1. Bản chất ảnh số & Quan hệ hình học giữa các Pixel (Chương 1–2)")
    add_p(
        doc,
        "Một ảnh số hai chiều được mô hình hóa bằng hàm rời rạc $f(x, y)$ trên lưới kích thước $M \\times N$ pixel. Với ảnh mức xám 8-bit, tổng số mức xám lượng tử hóa là $L = 2^8 = 256$, giá trị mỗi pixel nằm trong đoạn $[0, 255]$ ($0$ là đen tuyệt đối, $255$ là trắng tuyệt đối).",
    )
    add_bullet(doc, "4 điểm trực giao ngang/dọc: $(x+1, y), (x-1, y), (x, y+1), (x, y-1)$.", "4-lân cận $N_4(p)$: ")
    add_bullet(doc, "4 điểm góc chéo kết hợp với $N_4(p)$ tạo thành tập 8-lân cận $N_8(p)$. Đây là cơ sở để thuật toán cv2.findContours xác định vùng liên thông khép kín của hộp sọ.", "8-lân cận $N_8(p)$: ")
    add_bullet(doc, "Euclidean $D_e = \\sqrt{(x-s)^2 + (y-t)^2}$; City-block $D_4 = |x-s| + |y-t|$; Chessboard $D_8 = \\max(|x-s|, |y-t|)$.", "3 phép đo khoảng cách: ")

    add_h2(doc, "1.2. Biến đổi điểm ảnh & Điều chỉnh độ sáng (Chương 3)")
    add_p(doc, "Biến đổi điểm ảnh tác động độc lập lên từng pixel theo dạng $s = T(r)$, trong đó $r$ là mức xám đầu vào và $s$ là mức xám đầu ra:")
    add_styled_table(
        doc,
        "Bảng 1.1: Tổng hợp các phép biến đổi điểm ảnh trong giáo trình",
        ["Phép biến đổi", "Công thức toán học", "Ý nghĩa & Đánh giá với ảnh MRI"],
        [
            ["Âm bản (Image Negatives)", "$s = (L - 1) - r$", "Đảo đen thành trắng; không dùng cố định cho MRI vì đảo quy ước mô não và khối u."],
            ["Logarithmic", "$s = c \\cdot \\log(1 + r)$", "Kéo dãn vùng tối, nén dải động vùng sáng; dễ làm mất tương phản chi tiết trong lõi u sáng."],
            ["Power-Law (Hiệu chỉnh Gamma)", "$s = c \\cdot r^{\\gamma}$", "Rất hữu ích cho MRI: $\\gamma < 1$ làm sáng mô tối, $\\gamma > 1$ làm tối ảnh. Dùng làm Gamma Augmentation ($\\gamma \\in [0.85, 1.15]$)."],
            ["Tách mặt phẳng Bit", "Tách 8 bit (LSB → MSB)", "Bit 7–8 chứa cấu trúc chính, Bit 1–2 chủ yếu là nhiễu; ít dùng trực tiếp trong pipeline CNN."],
        ],
        center_cols={0},
    )

    add_h2(doc, "1.3. Histogram & Cân bằng tương phản (Chương 4)")
    add_p(
        doc,
        "Xác suất xuất hiện của mức xám $r_k$ là $p_r(r_k) = \\frac{n_k}{M \\cdot N}$. Cân bằng Histogram toàn cục (Global HE) dùng hàm phân phối tích lũy (CDF) để trải đều dải mức xám:",
    )
    add_equation(doc, r"s_k = \text{round}\left((L - 1) \sum_{j=0}^{k} p_r(r_j)\right)", "Công thức (1.1)")
    add_p(
        doc,
        "Điểm mấu chốt cần nhớ khi vấn đáp: Ảnh MRI có nền đen ($r \\approx 0$) chiếm 50%–70% diện tích. Nếu dùng Global HE trực tiếp, CDF bị kéo vọt lên ngay từ mức xám thấp, khiến vùng mô não bị tăng sáng gắt quá mức và làm lộ nhiễu hạt nền. Vì vậy đồ án chuyển sang dùng CLAHE (xem Phần 2).",
    )

    add_h2(doc, "1.4. Lọc trong miền không gian (Chương 5)")
    add_p(
        doc,
        "Phép tương quan (Correlation: $w \\star f$) trượt mặt nạ $w(s, t)$ trên ảnh $f(x+s, y+t)$, còn phép tích chập (Convolution: $w * f$) xoay mặt nạ $180^{\\circ}$ trước khi trượt (nếu mặt nạ đối xứng thì hai phép cho kết quả giống hệt nhau).",
    )
    add_styled_table(
        doc,
        "Bảng 1.2: Các bộ lọc miền không gian cốt lõi trong giáo trình",
        ["Bộ lọc", "Công thức / Mặt nạ", "Tác dụng & Vai trò trong đồ án"],
        [
            ["Box Filter (3×3)", "Trung bình cộng 9 pixel (trọng số $1/9$)", "Làm mờ đều, làm nhòe ranh giới khối u nên không dùng."],
            ["Weighted Average", "Tâm $4/16$, 4 cạnh $2/16$, 4 góc $1/16$", "Giảm độ nhòe hơn Box Filter nhưng vẫn là lọc tuyến tính làm mờ cạnh."],
            ["Gaussian 2D", "$h(x,y) = \\frac{1}{2\\pi\\sigma^2} \\exp\\left(-\\frac{x^2+y^2}{2\\sigma^2}\\right)$", "Dùng kernel $5 \\times 5$ làm mượt nhẹ trước khi phân ngưỡng Otsu tìm hộp sọ."],
            ["Median Filter (3×3)", "$g(x,y) = \\text{median}\\{ f(s,t) \\mid (s,t) \\in S_{xy} \\}$", "Khử nhiễu xung rời rạc mà VẪN BẢO TOÀN ĐỘ SẮC NÉT biên khối u."],
            ["Toán tử Sobel", "$M = \\sqrt{g_x^2 + g_y^2}; \\alpha = \\arctan\\left(\\frac{g_y}{g_x}\\right)$", "Tính cường độ & hướng biên; dùng trích xuất đặc trưng cho Baseline SVM."],
            ["Composite Laplacian", "Mặt nạ tâm $+5$ (4-lân cận $-1$) hoặc $+9$", "Làm sắc nét nhưng khuếch đại nhiễu mạnh nên không dùng cố định trên MRI."],
        ],
        center_cols={0},
    )

    add_h2(doc, "1.5. Lọc trong miền tần số (Chương 6)")
    add_p(
        doc,
        "Theo Định lý Tích chập, lọc không gian $f(x,y) * h(x,y)$ tương đương phép nhân $F(u,v) \\cdot H(u,v)$ trong miền tần số sau Biến đổi Fourier Rời rạc 2 Chiều (2D DFT), sử dụng công thức Euler $e^{-j\\theta} = \\cos(\\theta) - j\\sin(\\theta)$. Trước khi biến đổi, ảnh được nhân với $(-1)^{x+y}$ để dịch gốc tần số DC $F(0,0)$ (tỷ lệ với mức xám trung bình toàn ảnh) về tâm $(M/2, N/2)$.",
    )
    add_p(
        doc,
        "Ba bộ lọc thông thấp phổ biến dựa trên khoảng cách $D(u,v)$ đến tâm và tần số cắt $D_0$ gồm: Lý tưởng (ILPF — gây gợn sóng ringing), Butterworth (BLPF bậc $n$: $H(u,v) = \\frac{1}{1 + (D/D_0)^{2n}}$), và Gaussian (GLPF: $H(u,v) = \\exp\\left(-\\frac{D^2}{2D_0^2}\\right)$). Trong đồ án, lọc không gian (Median $3 \\times 3$ + Gaussian $5 \\times 5$) được ưu tiên vì nhanh hơn nhiều so với 2D DFT/IDFT khi suy luận thời gian thực trên Web.",
    )


def build_part2(doc):
    add_chapter(doc, "PHẦN 2: TIỀN XỬ LÝ NÂNG CAO CHO ẢNH MRI (NGOÀI GIÁO TRÌNH)")

    add_h2(doc, "2.1. Phân ngưỡng tự động Otsu & Cắt vùng não (ROI Cropping)")
    add_p(
        doc,
        "Để loại bỏ phần nền đen thừa xung quanh hộp sọ (giúp khối u chiếm tỷ lệ điểm ảnh lớn hơn khi resize về 224×224), hệ thống dùng phương pháp Otsu [7]. Thuật toán duyệt qua mọi ngưỡng T ∈ [0, 255] để tìm ngưỡng T* cực đại hóa phương sai giữa hai lớp (nền và mô não):",
    )
    add_equation(doc, r"\sigma_B^2(T) = \omega_0(T) \cdot \omega_1(T) \cdot [\mu_0(T) - \mu_1(T)]^2", "Công thức (2.1)")
    add_p(
        doc,
        "Sau khi thu được mặt nạ nhị phân, hàm cv2.findContours trích xuất các đường bao ngoài. Đường bao có diện tích lớn nhất (điều kiện ≥ 5% diện tích ảnh để tránh nhiễu) được chọn làm khung cắt ROI cộng thêm lề 8 pixel.",
    )

    add_h2(doc, "2.2. Cân bằng tương phản cục bộ CLAHE")
    add_p(
        doc,
        "Khắc phục nhược điểm cháy sáng của Global HE, CLAHE [6] chia ảnh thành lưới các vùng nhỏ (tileGridSize = 8×8) và cân bằng Histogram trên từng ô, đồng thời cắt ngọn các cột vượt quá ngưỡng clipLimit = 2.0 rồi phân phối đều phần dư xuống toàn bộ Histogram. Kết quả là ranh giới giữa mô lành và khối u trở nên sắc nét mà nền đen vẫn giữ nguyên.",
    )
    add_figure(doc, DOCS / "preprocessing_steps.png", "Hình 2.1: Minh họa trực quan chuỗi 4 bước tiền xử lý trên ảnh MRI thực tế.", width_in=5.8)

    add_h2(doc, "2.3. Lọc trùng MD5 chống Data Leakage & Chuẩn hóa đầu vào")
    add_p(
        doc,
        "Một lỗi nghiêm trọng khi làm việc với bộ dữ liệu Kaggle là có nhiều ảnh trùng lặp nằm ở cả tập Training và Testing. Hệ thống tính mã băm MD5 (128-bit) cho từng file ảnh: quét toàn bộ tập Test trước để lưu vào tập SeenHashes, sau đó mới quét tập Train và loại bỏ mọi ảnh có mã băm đã tồn tại. Bước này đã loại bỏ chính xác 187 ảnh trùng (16 ở Test, 171 ở Train), đảm bảo 1.584 ảnh Test hoàn toàn độc lập.",
    )
    add_p(
        doc,
        "Cuối cùng, ảnh được chuyển đồng nhất về 1 kênh xám (L), resize về $224 \\times 224$ và chuẩn hóa cường độ về $[-1, 1]$ qua công thức: $x_{\\text{norm}} = \\frac{x / 255.0 - 0.5}{0.5}$. Trong lúc huấn luyện, tập Train được áp dụng Augmentation bảo toàn giải phẫu: lật ngang ($p=0.5$), xoay nhẹ $\\pm 12^{\\circ}$, và hiệu chỉnh Gamma ngẫu nhiên $\\gamma \\in [0.85, 1.15]$.",
    )


def build_part3(doc):
    add_chapter(doc, "PHẦN 3: HỌC MÁY CỔ ĐIỂN & MẠNG CNN TỰ XÂY DỰNG (NGOÀI GIÁO TRÌNH)")

    add_h2(doc, "3.1. Baseline truyền thống: Sobel Orientation + Histogram + SVM")
    add_p(
        doc,
        "Để làm mốc đối chứng với Deep Learning, đồ án xây dựng bộ trích xuất đặc trưng thủ công kết hợp Chương 4 và Chương 5: ảnh $128 \\times 128$ đã tiền xử lý được tính Sobel ($g_x, g_y$), chia thành lưới $8 \\times 8$ ô, mỗi ô gom biên độ Gradient vào 9 bin góc hướng $[0^{\\circ}, 180^{\\circ})$ tạo thành vector 576 chiều (chuẩn hóa $L_2$), ghép thêm Histogram mức xám 32 bins thành vector 608 chiều. Vector này được chuẩn hóa z-score (StandardScaler: $z = \\frac{x - \\mu}{\\sigma}$) rồi đưa vào bộ phân loại SVM nhân RBF (Support Vector Machine [10]). Nhờ pipeline tiền xử lý tốt, mô hình đạt 98,23% Accuracy trên Test, nhưng nhược điểm là không có khả năng chỉ ra vị trí khối u trên ảnh.",
    )

    add_h2(doc, "3.2. Các thành phần cốt lõi trong BrainTumorCNN")
    add_bullet(doc, "Trích xuất đặc trưng không gian cục bộ thông qua các bộ lọc 3×3 học trực tiếp từ dữ liệu.", "Conv2d: ")
    add_bullet(doc, "Chuẩn hóa đầu ra mỗi kênh trong mini-batch về trung bình 0, phương sai 1, giúp ổn định gradient và tăng tốc hội tụ.", "BatchNorm2d: ")
    add_bullet(doc, "Thay thế lớp Flatten (256 × 14 × 14 = 50.176 nút) bằng trung bình toàn cục mỗi kênh (chỉ còn 256 nút), giảm mạnh số tham số và chống overfitting.", "Global Average Pooling (GAP): ")
    add_bullet(doc, "Ngẫu nhiên tắt 30% nơ-ron (p=0.3) lúc train để ép mạng không phụ thuộc vào một vài đặc trưng cục bộ.", "Dropout: ")

    add_h2(doc, "3.3. Hai cải tiến kiến trúc: Residual Connection & SE-Block")
    add_p(
        doc,
        "1) Residual Skip Connection [2]: Thay vì học ánh xạ trực tiếp $H(x)$, khối tích chập học phần dư $F(x) = H(x) - x$ và cộng tắt đầu vào: $y = \\text{ReLU}(F(x) + \\text{Shortcut}(x))$. Khi lan truyền ngược, gradient đi qua nhánh cộng không bị triệt tiêu, giúp mạng train từ đầu hội tụ sâu và ổn định hơn.",
    )
    add_p(
        doc,
        "2) Squeeze-and-Excitation (SE-Block) [3]: Thực hiện 'Squeeze' bằng GlobalAvgPool2d để nén mỗi kênh thành 1 giá trị đại diện, sau đó 'Excitation' qua 2 tầng Linear (nén tỷ lệ reduction=8, ReLU, Sigmoid) để sinh bộ trọng số $\\in (0, 1)$ nhân lại vào 256 kênh đặc trưng. Cơ chế này giúp mạng tự động khuếch đại các kênh nhạy với khối u và triệt tiêu kênh nhiễu.",
    )
    add_figure(doc, DOCS / "cnn_architecture_diagram.png", "Hình 3.1: Kiến trúc hoàn chỉnh của mạng BrainTumorCNN (1.248.098 tham số).", width_in=6.0)

    add_h2(doc, "3.4. Hàm mất mát có trọng số & Bộ tối ưu AdamW + CosineAnnealingLR")
    add_p(
        doc,
        "Vì tập Train mất cân bằng (no=1.281, yes=4.148), hàm mất mát Weighted Cross-Entropy gán trọng số $w_c = \\frac{N}{2 \\cdot N_c}$ để phạt nặng hơn khi đoán sai lớp thiểu số. Bộ tối ưu AdamW (lr=1e-3, weight_decay=1e-4) tách biệt suy giảm trọng số khỏi bước cập nhật momentum, kết hợp CosineAnnealingLR giảm mượt learning rate theo hàm cosin về gần 0 ở Epoch 25.",
    )


def build_part4(doc):
    add_chapter(doc, "PHẦN 4: GIẢI THÍCH MÔ HÌNH, ĐÁNH GIÁ & MỞ RỘNG")

    add_h2(doc, "4.1. Thuật toán Grad-CAM (Gradient-weighted Class Activation Mapping)")
    add_p(
        doc,
        "Grad-CAM [4] mở hộp đen của CNN bằng cách đo mức độ ảnh hưởng của từng bản đồ đặc trưng $A^k$ tại tầng tích chập cuối (stage4 kích thước $14 \\times 14$) lên điểm số dự đoán $y^c$:",
    )
    add_equation(doc, r"\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k} \quad ; \quad L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)", "Công thức (4.1)")
    add_p(
        doc,
        "Trong PyTorch, hệ thống gắn register_forward_hook để bắt $A^k$ và register_full_backward_hook để bắt gradient $\\frac{\\partial y^c}{\\partial A^k}$. Áp dụng ReLU giúp chỉ giữ lại những vùng có đóng góp dương vào quyết định 'Có khối u', sau đó nội suy Bicubic lên $224 \\times 224$ và trộn màu JET lên ảnh MRI gốc với hệ số độ mờ $\\alpha$.",
    )
    add_figure(doc, DOCS / "gradcam_samples.png", "Hình 4.1: Kết quả Grad-CAM khoanh vùng chính xác khối u trên các lát cắt MRI.", width_in=5.0)

    add_h2(doc, "4.2. Các độ đo đánh giá & Kiểm thử độ bền vững (Robustness)")
    add_bullet(doc, "$\\text{Accuracy} = \\frac{TP+TN}{\\text{Tổng}}$; $\\text{Precision} = \\frac{TP}{TP+FP}$ (tránh báo động giả); $\\text{Recall} = \\frac{TP}{TP+FN}$ (tránh bỏ sót bệnh — cực kỳ quan trọng trong y tế); $F_1 = \\frac{2 \\cdot P \\cdot R}{P+R}$.", "Chỉ số phân loại: ")
    add_bullet(doc, "ROC-AUC đo diện tích dưới đường cong TPR–FPR tại mọi ngưỡng; $\\text{FPS} = \\frac{1000}{t_{\\text{ms}}}$ đo tốc độ thực thi.", "ROC-AUC & FPS: ")
    add_bullet(doc, "Đánh giá trên 4 kịch bản suy giảm: Nhiễu Gaussian ($\\sigma=15$), Làm mờ Gaussian Blur ($5 \\times 5$), Giảm sáng ($\\gamma=1.4$) và Tăng sáng ($\\gamma=0.7$).", "Độ bền vững: ")

    add_h2(doc, "4.3. Hướng mở rộng: Kiến trúc U-Net cho bài toán Segmentation")
    add_p(
        doc,
        "Mạng U-Net [5] (cài đặt sẵn trong models/unet_model.py) gồm nhánh Encoder thu nhỏ kích thước để nắm ngữ cảnh và nhánh Decoder dùng ConvTranspose2d phóng đại lại kích thước ảnh gốc, kết hợp Skip Connection nối trực tiếp đặc trưng chi tiết từ Encoder sang Decoder. Để huấn luyện thực tế, cần bộ dữ liệu có mặt nạ từng pixel (như LGG MRI Segmentation hoặc BraTS) và hàm mất mát $\\text{Dice Loss} = 1 - \\frac{2|P \\cap G|}{|P|+|G|}$.",
    )


def build_part5(doc):
    add_chapter(doc, "PHẦN 5: BẢNG ÁNH XẠ LÝ THUYẾT ↔ MÃ NGUỒN THỰC TẾ")
    add_p(
        doc,
        "Bảng dưới đây giúp bạn tra cứu tức thì mỗi khái niệm hoặc công thức toán học nằm ở đâu trong mã nguồn dự án C:\\Users\\Admin\\PycharmProjects\\brain-tumor-detection:",
    )
    add_styled_table(
        doc,
        "Bảng 5.1: Ma trận ánh xạ Khái niệm / Công thức với File & Hàm trong dự án",
        ["Khái niệm / Công thức", "File mã nguồn", "Hàm / Lớp thực thi cụ thể"],
        [
            ["Phân ngưỡng Otsu & Cắt ROI Contour", "scripts/preprocessing.py", "crop_brain_roi()"],
            ["Lọc Trung vị 3×3 bảo toàn biên", "scripts/preprocessing.py", "apply_median_filter()"],
            ["Cân bằng tương phản cục bộ CLAHE", "scripts/preprocessing.py", "apply_clahe()"],
            ["Lọc trùng MD5 chống Data Leakage", "scripts/dataset.py", "_file_md5(), collect_mri_samples()"],
            ["Gamma Augmentation (s = c · r^γ)", "scripts/dataset.py", "BrainMRIDataset._augment_image()"],
            ["Chuẩn hóa [-1, 1] & Resize 224×224", "scripts/dataset.py", "BrainMRIDataset.__getitem__()"],
            ["Sobel Orientation + Histogram + SVM", "scripts/baseline_classical.py", "extract_classical_features(), main()"],
            ["Squeeze-and-Excitation (SE-Block)", "models/cnn_model.py", "SqueezeAndExcitationBlock"],
            ["Residual Skip Connection + SE", "models/cnn_model.py", "ResidualSEBlock, BrainTumorCNN"],
            ["Mô hình đối chứng không cải tiến", "models/cnn_model.py", "PlainCNN"],
            ["Weighted Cross-Entropy & CosineAnnealingLR", "scripts/train.py", "compute_class_weights(), main()"],
            ["Grad-CAM (Forward/Backward Hooks)", "models/gradcam.py", "GradCAM.generate(), overlay_gradcam()"],
            ["U-Net mở rộng Segmentation", "models/unet_model.py", "UNet, DoubleConv"],
            ["Kiểm thử độ bền vững (Nhiễu/Mờ/Gamma)", "scripts/error_and_robustness.py", "PerturbedMRIDataset"],
            ["Web Demo hiển thị 5 bước trung gian & FPS", "app/main.py & index.html", "predict()"],
        ],
        center_cols={1},
    )


def build_part6(doc):
    add_chapter(doc, "PHẦN 6: BỘ 10 CÂU HỎI VẤN ĐÁP & GỢI Ý TRẢ LỜI BẢO VỆ")
    qas = [
        (
            "Câu 1: Tại sao không dùng Global Histogram Equalization mà phải dùng CLAHE?",
            "Vì ảnh MRI có nền đen chiếm >50% diện tích, Global HE sẽ kéo lệch hàm CDF làm vùng mô não bị cháy sáng và lộ nhiễu nền. CLAHE cân bằng cục bộ trên từng ô 8×8 và giới hạn ngưỡng clipLimit=2.0 nên tăng rõ ranh giới khối u mà không làm cháy nền.",
        ),
        (
            "Câu 2: Tại sao chọn Lọc Trung vị 3×3 thay vì Box Filter hoặc Gaussian làm mờ?",
            "Box Filter và Gaussian làm mượt tuyến tính sẽ làm nhòe ranh giới khối u. Lọc Trung vị là lọc phi tuyến thống kê thứ tự, giúp triệt tiêu nhiễu hạt rời rạc mà vẫn giữ sắc nét biên khối u; dùng kernel 3×3 để không làm mất các khối u nhỏ.",
        ),
        (
            "Câu 3: Bước lọc trùng MD5 có tác dụng gì và đã loại bỏ bao nhiêu ảnh?",
            "Nhiều ảnh MRI trong bộ Kaggle bị lặp giữa Training và Testing. Quét MD5 tập Testing trước rồi lọc Training đã loại bỏ 187 ảnh trùng (16 ở Test, 171 ở Train), đảm bảo không có Data Leakage và phản ánh đúng độ chính xác tổng quát hóa (1.584 ảnh Test độc lập).",
        ),
        (
            "Câu 4: Vì sao tự xây dựng BrainTumorCNN từ đầu mà không dùng Pretrained ResNet/VGG?",
            "Ảnh MRI là ảnh xám có cấu trúc giải phẫu lặp lại, không cần 25–138 triệu tham số học trên ảnh tự nhiên RGB của ImageNet. BrainTumorCNN tự thiết kế chỉ có 1,24 triệu tham số (~5 MB), chạy nhanh trên cả CPU (2,5 FPS) mà vẫn đạt 96,84% Accuracy.",
        ),
        (
            "Câu 5: Residual Connection và SE-Block cải thiện mô hình như thế nào (chứng minh bằng số liệu)?",
            "Trên cùng 20 epoch và ảnh gốc, PlainCNN (không Residual, không SE) chỉ đạt 91,98% Test Acc, còn BrainTumorCNN đạt 96,15% (+4,17% Accuracy và +5,58% Recall) nhờ truyền gradient ổn định và tái hiệu chuẩn kênh đặc trưng.",
        ),
        (
            "Câu 6: Tại sao dùng Global Average Pooling thay cho Flatten trước lớp Linear cuối?",
            "Flatten biến tensor 256×14×14 thành 50.176 nút, dễ gây phình tham số và overfitting trên tập y tế nhỏ. Global Average Pooling nén xuống 256 giá trị trung bình kênh, vừa chống overfitting vừa liên kết trực tiếp với trọng số Grad-CAM.",
        ),
        (
            "Câu 7: Grad-CAM hoạt động thế nào và tại sao gắn Hook vào tầng stage4 (14×14)?",
            "Grad-CAM lấy gradient của lớp dự đoán theo feature map tại stage4, tính trung bình toàn cục để làm trọng số cho từng kênh rồi cộng tổ hợp qua ReLU. Chọn tầng 14×14 giúp bản đồ nhiệt giữ đủ độ phân giải không gian để khoanh sát khối u.",
        ),
        (
            "Câu 8: Baseline truyền thống (Sobel + Histogram + SVM) đạt 98,23%, vậy tại sao vẫn cần CNN?",
            "Baseline đạt 98,23% chủ yếu nhờ bộ tiền xử lý tốt (ROI + Median + CLAHE) và đặc trưng thủ công 608 chiều, nhưng SVM chỉ đưa ra nhãn 0/1 mà không thể trực quan hóa vùng khối u (Grad-CAM) để bác sĩ kiểm chứng như CNN.",
        ),
        (
            "Câu 9: Giải thích kết quả Robustness: vì sao nhiễu Gaussian σ=15 làm Accuracy giảm xuống 54,48%?",
            "Vì mô hình Raw 25 epoch được huấn luyện trên ảnh gốc chưa qua lọc nhiễu và không có Noise Augmentation, nên nhiễu hạt nặng làm lệch phân phối kích hoạt (dù ROC-AUC vẫn 0,9461). Giải pháp đã kiểm chứng là bật bộ lọc Trung vị 3×3 trong tiền xử lý.",
        ),
        (
            "Câu 10: Muốn mở rộng sang Segmentation tách vùng khối u bằng U-Net thì cần bổ sung gì?",
            "Mã nguồn đã có sẵn kiến trúc UNet thuần PyTorch (models/unet_model.py). Để huấn luyện thực tế cần bổ sung dataset có ground-truth mask từng pixel (như LGG MRI hoặc BraTS) và dùng hàm mất mát Dice Loss + BCE.",
        ),
    ]
    for q, a in qas:
        add_p(doc, "", bold_prefix=q)
        add_p(doc, a, bold_prefix="Trả lời: ")


def main():
    doc = setup_document()
    build_front(doc)
    build_part1(doc)
    build_part2(doc)
    build_part3(doc)
    build_part4(doc)
    build_part5(doc)
    build_part6(doc)
    doc.save(OUT_HANDBOOK)
    print(f"[Done] Đã tạo Cẩm nang kiến thức tại: {OUT_HANDBOOK}")


if __name__ == "__main__":
    main()
