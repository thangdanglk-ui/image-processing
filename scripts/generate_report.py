import csv
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from scripts.report_helpers import (
    DOCS,
    OUT_DOCX,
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
from scripts.report_extra import (
    append_ch2_math_foundations,
    append_ch3_tumor_types,
    append_ch4_details,
    append_ch5_analysis,
    append_ch6_api_specs,
)


def build_cover_and_front_matter(doc):
    for text, size, bold, space in [
        ("TRƯỜNG ĐẠI HỌC SƯ PHẠM KỸ THUẬT TP. HỒ CHÍ MINH", 14, True, 4),
        ("KHOA CÔNG NGHỆ THÔNG TIN", 13, True, 36),
        ("BÁO CÁO ĐỒ ÁN CUỐI KỲ", 18, True, 8),
        ("MÔN HỌC: XỬ LÝ ẢNH SỐ", 14, True, 28),
        ("ĐỀ TÀI:", 13, True, 6),
        ("PHÁT HIỆN KHỐI U NÃO TRÊN ẢNH MRI BẰNG MẠNG NƠ-RON TÍCH CHẬP\nTỰ XÂY DỰNG VÀ TRỰC QUAN HÓA GRAD-CAM", 16, True, 48),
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
        "THÔNG TIN NHÓM THỰC HIỆN",
        ["STT", "Họ và tên sinh viên", "MSSV", "Vai trò chính"],
        [
            ["1", "Trần Đăng Thắng", "24110333", "Kiến trúc BrainTumorCNN, Grad-CAM, Pipeline dữ liệu & Thí nghiệm so sánh"],
            ["2", "Nguyễn Trung Hải", "24110207", "Tiền xử lý ảnh MRI, Web Demo FastAPI & Đánh giá độ bền vững"],
        ],
        center_cols={0, 2},
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(36)
    r = p.add_run("TP. Hồ Chí Minh, tháng 12 năm 2026")
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)

    # Mục lục tóm tắt (không tính vào 40 trang nội dung)
    add_chapter(doc, "MỤC LỤC")
    toc_items = [
        "CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI",
        "CHƯƠNG 2: TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH SỐ VÀ HỌC SÂU",
        "CHƯƠNG 3: MÔ TẢ BÀI TOÁN VÀ BỘ DỮ LIỆU BRAIN TUMOR MRI",
        "CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG",
        "CHƯƠNG 5: THÍ NGHIỆM, KẾT QUẢ VÀ SO SÁNH",
        "CHƯƠNG 6: DEMO ỨNG DỤNG WEB VÀ CÔNG CỤ DÒNG LỆNH",
        "CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN",
        "CHƯƠNG 8: TÀI LIỆU THAM KHẢO (CHUẨN IEEE)",
    ]
    for item in toc_items:
        add_p(doc, item, bold_prefix="• ")

    add_h2(doc, "Danh mục hình ảnh minh họa")
    figs = [
        "Hình 3.1: Phân bố số lượng ảnh theo lớp trên tập Train+Val và Test độc lập",
        "Hình 4.1: Sơ đồ Pipeline tổng thể hệ thống phát hiện khối u não trên ảnh MRI",
        "Hình 4.2: Minh họa các bước tiền xử lý (Ảnh gốc, Cắt ROI, Trung vị 3×3, CLAHE)",
        "Hình 4.3: Kiến trúc mạng BrainTumorCNN tự xây dựng (1.248.098 tham số)",
        "Hình 5.1: Đường cong hội tụ Loss và Accuracy trong 25 epoch huấn luyện",
        "Hình 5.2: Ma trận nhầm lẫn (Confusion Matrix) trên 1.584 ảnh Test độc lập",
        "Hình 5.3: Biểu đồ so sánh Ablation Study giữa các biến thể mô hình",
        "Hình 5.4: Minh họa bản đồ nhiệt Grad-CAM trên các mẫu ảnh MRI có khối u",
        "Hình 5.5: Phân tích định tính các trường hợp dự đoán Đúng (TP/TN) và Sai (FN)",
        "Hình 5.6: Biểu đồ đánh giá độ bền vững dưới tác động nhiễu, làm mờ và đổi sáng",
    ]
    for f in figs:
        add_p(doc, f)


def build_chapter_1(doc):
    add_chapter(doc, "CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI")

    add_h2(doc, "1.1. Đặt vấn đề và bối cảnh lâm sàng")
    add_p(
        doc,
        "Khối u não là một trong những bệnh lý thần kinh nguy hiểm nhất với tỷ lệ tử vong cao nếu không được phát hiện sớm và can thiệp kịp thời. Trong thực hành lâm sàng hiện đại, chụp cộng hưởng từ (Magnetic Resonance Imaging — MRI) là phương thức chẩn đoán hình ảnh tiêu chuẩn vàng để khảo sát nhu mô não nhờ độ tương phản mô mềm vượt trội và không sử dụng bức xạ ion hóa so với chụp cắt lớp vi tính (CT) [1].",
    )
    add_p(
        doc,
        "Tuy nhiên, việc đọc và phân tích hàng trăm lát cắt MRI cho mỗi bệnh nhân hoàn toàn thủ công đòi hỏi bác sĩ chẩn đoán hình ảnh có chuyên môn sâu, tốn nhiều thời gian và dễ bị ảnh hưởng bởi yếu tố mệt mỏi thị giác. Các khối u có hình dạng, kích thước, vị trí và cường độ sáng rất đa dạng (như u thần kinh đệm Glioma, u màng não Meningioma, u tuyến yên Pituitary), đặc biệt ở giai đoạn sớm khi ranh giới khối u còn mờ nhạt hoặc bị nhiễu hạt từ thiết bị thu nhận.",
    )
    add_p(
        doc,
        "Sự kết hợp giữa các kỹ thuật Xử lý ảnh số kinh điển (Digital Image Processing) nhằm chuẩn hóa chất lượng ảnh đầu vào và Học sâu (Deep Learning) để tự động trích xuất đặc trưng phân cấp mở ra hướng tiếp cận hiệu quả cho hệ thống hỗ trợ sàng lọc. Tuy nhiên, trong lĩnh vực y tế, một mô hình 'hộp đen' chỉ trả về nhãn phân loại là chưa đủ; bác sĩ cần nhìn thấy vùng tổn thương mà mô hình dựa vào để ra quyết định. Do đó, việc tích hợp cơ chế giải thích trực quan như Grad-CAM (Gradient-weighted Class Activation Mapping) [4] đóng vai trò then chốt.",
    )

    add_h2(doc, "1.2. Mục tiêu của đồ án")
    add_p(doc, "Đồ án hướng tới các mục tiêu kỹ thuật và học thuật cụ thể sau:")
    add_bullet(
        doc,
        "Xây dựng hoàn chỉnh pipeline phát hiện khối u não trên ảnh MRI (bài toán phân loại nhị phân: Có khối u / Không có khối u) từ dữ liệu thực tế mà không phụ thuộc vào trọng số học chuyển giao (Pretrained ImageNet).",
        "Tự thiết kế và huấn luyện từ đầu: ",
    )
    add_bullet(
        doc,
        "Áp dụng có chọn lọc các kỹ thuật xử lý ảnh số trong giáo trình (phân ngưỡng Otsu tách ROI vùng não, lọc trung vị bảo toàn biên, cân bằng tương phản cục bộ CLAHE, biến đổi Gamma và bộ trích xuất đặc trưng Sobel Gradient) nhằm cải thiện chất lượng ảnh và làm đối chứng thực nghiệm.",
        "Kết hợp xử lý ảnh truyền thống: ",
    )
    add_bullet(
        doc,
        "Tự cài đặt cơ chế Grad-CAM bằng Forward/Backward Hooks trong PyTorch để tạo bản đồ nhiệt chồng lên ảnh MRI gốc, giúp xác minh mô hình thực sự tập trung vào vùng khối u.",
        "Trực quan hóa và giải thích mô hình: ",
    )
    add_bullet(
        doc,
        "Thực hiện so sánh công bằng giữa Baseline truyền thống (Sobel + Histogram + SVM), mô hình CNN cơ sở (PlainCNN), mô hình cải tiến (BrainTumorCNN với Residual + SE-Block), thí nghiệm tiền xử lý và đánh giá độ bền vững dưới nhiễu, làm mờ, biến đổi độ sáng.",
        "Đánh giá khoa học toàn diện: ",
    )
    add_bullet(
        doc,
        "Triển khai ứng dụng Web Demo chạy thực tế bằng FastAPI cho phép tải ảnh MRI, hiển thị nhãn dự đoán, độ tin cậy, tốc độ suy luận và toàn bộ 5 ảnh trung gian của quy trình xử lý.",
        "Xây dựng ứng dụng minh họa: ",
    )

    add_h2(doc, "1.3. Phạm vi và đóng góp chính")
    add_p(
        doc,
        "Hệ thống tập trung giải quyết bài toán phân loại nhị phân trên lát cắt MRI 2D từ bộ dữ liệu Brain Tumor MRI Dataset (7.200 ảnh gốc, sau lọc trùng MD5 còn 7.013 ảnh hợp lệ). Ngoài nhiệm vụ chính, dự án cũng thiết kế sẵn kiến trúc mạng U-Net thuần PyTorch làm nền tảng cho hướng mở rộng phân đoạn vùng u (Segmentation) khi có thêm dữ liệu gán nhãn từng pixel.",
    )
    add_p(
        doc,
        "Đóng góp nổi bật của đồ án nằm ở việc kiểm soát chặt chẽ hiện tượng rò rỉ dữ liệu (Data Leakage) bằng lọc trùng mã băm MD5 giữa tập Training và Testing (loại bỏ 187 ảnh trùng), tự thiết kế mạng BrainTumorCNN gọn nhẹ (1,24 triệu tham số) nhưng đạt độ chính xác 96,84% (bản có tiền xử lý) và 96,65% / ROC-AUC 0,9966 (bản ảnh gốc 25 epoch) trên 1.584 ảnh Test độc lập.",
    )


def build_chapter_2(doc):
    add_chapter(doc, "CHƯƠNG 2: TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH SỐ VÀ HỌC SÂU")

    add_h2(doc, "2.1. Biểu diễn ảnh số và đặc điểm ảnh y tế MRI")
    add_p(
        doc,
        "Một ảnh số hai chiều được biểu diễn dưới dạng hàm cường độ rời rạc $f(x, y)$ trên lưới kích thước $M \\times N$ điểm ảnh (pixel), với mỗi phần tử nhận giá trị mức xám thuộc đoạn $[0, L - 1]$. Đối với ảnh 8-bit chuẩn hóa, $L = 2^8 = 256$ tương ứng dải mức xám từ $0$ (đen tuyệt đối) đến $255$ (trắng tuyệt đối) [1].",
    )
    add_p(
        doc,
        "Ảnh MRI não có đặc trưng vật lý khác biệt rõ rệt so với ảnh tự nhiên: (1) thông tin chẩn đoán chủ yếu nằm ở phân bố cường độ mức xám và cấu trúc hình thái mô não thay vì màu sắc RGB; (2) vùng nền xung quanh hộp sọ là khoảng đen đồng nhất chiếm 40%–70% diện tích khung hình; (3) ranh giới giữa mô lành, phù não và lõi khối u có thể mảnh và dễ bị ảnh hưởng bởi nhiễu Rician/Gaussian từ cuộn thu tín hiệu cộng hưởng từ.",
    )

    add_h2(doc, "2.2. Biến đổi điểm ảnh và Hiệu chỉnh Gamma (Power-Law)")
    add_p(
        doc,
        "Phép biến đổi điểm ảnh (Point Processing) tác động trực tiếp lên từng pixel độc lập theo công thức $s = T(r)$, trong đó $r$ là mức xám đầu vào và $s$ là mức xám đầu ra [1]. Một trong những hàm truyền phi tuyến hữu ích nhất cho ảnh MRI là biến đổi Luật hàm mũ (Power-Law / Gamma Correction):",
    )
    add_equation(doc, r"s = c \cdot r^{\gamma}", "Công thức (2.1)")
    add_p(
        doc,
        "Trong đó $c$ là hằng số chuẩn hóa (với ảnh chuẩn hóa về $[0, 1]$ thì $c = 1$), còn tham số $\\gamma$ điều khiển độ cong của hàm ánh xạ. Khi $\\gamma < 1$, các mức xám tối được kéo dãn ra, giúp làm rõ chi tiết mô mềm tối; ngược lại, khi $\\gamma > 1$, vùng sáng được nén và ảnh trở nên tối hơn. Trong đồ án này, biến đổi Gamma được sử dụng theo hai vai trò: làm phép tăng cường dữ liệu (Data Augmentation với $\\gamma \\in [0.85, 1.15]$) khi huấn luyện để mô hình bất biến với sự sai khác thiết bị chụp, và làm kịch bản kiểm thử độ bền vững ánh sáng ($\\gamma = 0.7$ và $\\gamma = 1.4$).",
    )

    add_h2(doc, "2.3. Kỹ thuật Histogram, Cân bằng Histogram và CLAHE")
    add_p(
        doc,
        "Biểu đồ tần suất mức xám (Histogram) thống kê số lượng pixel $n_k$ ứng với mỗi mức xám $r_k$, tạo thành phân phối xác suất rời rạc $p_r(r_k) = \\frac{n_k}{M \\cdot N}$. Cân bằng Histogram toàn cục (Global Histogram Equalization) sử dụng hàm phân phối tích lũy (CDF) để ánh xạ mức xám mới nhằm trải đều dải tương phản [1]:",
    )
    add_equation(doc, r"s_k = \text{round}\left((L - 1) \sum_{j=0}^{k} p_r(r_j)\right)", "Công thức (2.2)")
    add_p(
        doc,
        "Tuy nhiên, khi áp dụng Global Histogram Equalization trực tiếp lên ảnh MRI, mật độ điểm ảnh nền đen ($r \\approx 0$) cực lớn làm giá trị CDF tăng vọt ngay tại các mức xám thấp. Hệ quả là vùng mô não bị đẩy sáng gắt quá mức, làm mất chi tiết tinh tế và khuếch đại nhiễu nền. Để khắc phục, kỹ thuật CLAHE (Contrast Limited Adaptive Histogram Equalization) [6] chia ảnh thành các ô lưới nhỏ (ví dụ $8 \\times 8$), tính Histogram cục bộ trên từng ô và cắt ngọn các cột vượt quá ngưỡng giới hạn tương phản (clipLimit = 2.0) trước khi nội suy song tuyến tính. Nhờ vậy, CLAHE tăng cường độ sắc nét ranh giới khối u mà không gây cháy sáng nền đen.",
    )

    add_h2(doc, "2.4. Lọc trong miền không gian: Trung vị, Gaussian và Sobel")
    add_h3(doc, "2.4.1. Bộ lọc làm mịn Gaussian 2D")
    add_p(
        doc,
        "Bộ lọc Gaussian sử dụng mặt nạ trọng số tuân theo phân phối chuẩn hai chiều $h(x, y) = \\frac{1}{2\\pi\\sigma^2} \\exp\\left(-\\frac{x^2 + y^2}{2\\sigma^2}\\right)$ [1]. Phép tích chập tuyến tính với mặt nạ Gaussian giúp làm mượt nhiễu tần số cao trước khi phân ngưỡng Otsu tìm biên hộp sọ. Trong bước cắt ROI, kernel $5 \\times 5$ được dùng để loại bỏ các đốm nhiễu nhỏ ngoài hộp sọ nhằm tránh tạo contour giả.",
    )
    add_h3(doc, "2.4.2. Bộ lọc Trung vị (Median Filter)")
    add_p(
        doc,
        "Khác với bộ lọc trung bình tuyến tính vốn làm nhòe cạnh, bộ lọc Trung vị thuộc nhóm lọc thống kê phi tuyến dựa trên thứ tự giá trị: $g(x, y) = \\text{median}\\{ f(s, t) \\mid (s, t) \\in S_{xy} \\}$ [1]. Khi trượt cửa sổ $3 \\times 3$ qua vùng có nhiễu xung rời rạc, giá trị ngoại lai bị đẩy về hai đầu dãy sắp xếp và phần tử chính giữa khôi phục lại mức xám lân cận mà vẫn giữ nguyên độ sắc nét của ranh giới khối u.",
    )
    add_h3(doc, "2.4.3. Toán tử Sobel và Vector Gradient")
    add_p(
        doc,
        "Toán tử Sobel ước lượng đạo hàm riêng bậc nhất theo hai phương ngang ($g_x$) và dọc ($g_y$) thông qua cặp mặt nạ $3 \\times 3$ có trọng số nhấn mạnh hàng/cột trung tâm. Độ lớn Gradient $M(x, y) = \\sqrt{g_x^2 + g_y^2}$ và hướng Gradient $\\alpha(x, y) = \\arctan\\left(\\frac{g_y}{g_x}\\right)$ phản ánh cường độ và hướng của đường biên [1]. Trong đồ án, Sobel được dùng để xây dựng bộ trích xuất đặc trưng định hướng Gradient cho mô hình Baseline học máy cổ điển.",
    )

    add_h2(doc, "2.5. Phân ngưỡng Otsu và trích xuất đường bao (Contours)")
    add_p(
        doc,
        "Phương pháp Otsu (1979) [7] tự động tìm ngưỡng tối ưu $T^*$ bằng cách cực đại hóa phương sai giữa hai lớp $\\sigma_B^2(T) = \\omega_0(T)\\omega_1(T)[\\mu_0(T) - \\mu_1(T)]^2$, tương đương cực tiểu hóa phương sai nội lớp. Do ảnh MRI có hai vùng cường độ phân tách rõ rệt giữa nền đen và nhu mô não/hộp sọ, phân ngưỡng Otsu tách được mặt nạ nhị phân vùng đầu rất ổn định mà không cần chọn ngưỡng thủ công. Sau khi tìm đường bao ngoài (cv2.findContours), đường bao có diện tích lớn nhất được chọn làm khung giới hạn (Bounding Box) để cắt bỏ nền đen thừa.",
    )

    add_h2(doc, "2.6. Mạng tích chập, Residual, SE-Block, Grad-CAM và U-Net")
    add_p(
        doc,
        "Mạng nơ-ron tích chập (CNN) học trực tiếp các bộ lọc không gian từ dữ liệu thô. Khi huấn luyện mạng sâu từ đầu (from scratch) trên tập dữ liệu y tế kích thước vừa phải, hai thách thức lớn là suy giảm gradient (vanishing gradient) và quá khớp (overfitting). Kết nối dư (Residual Connection) [2] giải quyết vấn đề đầu tiên bằng cách cộng trực tiếp đầu vào vào đầu ra khối tích chập: $y = F(x) + x$, giúp gradient truyền thẳng qua các tầng. Khối chú ý kênh Squeeze-and-Excitation (SE-Block) [3] thực hiện nén toàn cục (Global Average Pooling) rồi học trọng số tái hiệu chuẩn từng kênh đặc trưng, giúp mạng tự động khuếch đại các kênh nhạy với cấu trúc bất thường của khối u.",
    )
    add_p(
        doc,
        "Để giải thích quyết định của mạng CNN, thuật toán Grad-CAM [4] tính gradient của điểm số lớp dự đoán $y^c$ theo bản đồ đặc trưng $A^k$ tại tầng tích chập cuối cùng, sau đó lấy trung bình toàn cục theo không gian để thu được trọng số $\\alpha_k^c$ và tổ hợp tuyến tính qua hàm ReLU: $L_{\\text{Grad-CAM}}^c = \\text{ReLU}\\left(\\sum_k \\alpha_k^c A^k\\right)$. Cuối cùng, kiến trúc U-Net [5] với cấu trúc Mã hóa – Giải mã đối xứng và kết nối nhảy (Skip Connections) được tích hợp sẵn trong mã nguồn nhằm chuẩn bị cho hướng mở rộng phân đoạn vùng u theo từng pixel.",
    )
    append_ch2_math_foundations(doc)


def build_chapter_3(doc):
    add_chapter(doc, "CHƯƠNG 3: MÔ TẢ BÀI TOÁN VÀ BỘ DỮ LIỆU BRAIN TUMOR MRI")

    add_h2(doc, "3.1. Phát biểu bài toán")
    add_p(
        doc,
        "Bài toán chính của đồ án là bài toán nhận dạng ảnh (Binary Image Classification): Cho đầu vào là một ảnh chụp cộng hưởng từ (MRI) não 2D I ∈ ℝ^{H × W}, hệ thống cần dự đoán nhãn y ∈ {0, 1} (trong đó 0 tương ứng 'Không có khối u' — no, và 1 tương ứng 'Có khối u' — yes) kèm xác suất tin cậy p ∈ [0, 1] và bản đồ nhiệt Grad-CAM chỉ rõ vùng nghi ngờ chứa khối u trên ảnh.",
    )

    add_h2(doc, "3.2. Nguồn dữ liệu và quy trình chuẩn hóa")
    add_p(
        doc,
        "Dữ liệu thực tế được thu thập từ bộ Brain Tumor MRI Dataset của tác giả Masoud Nickparvar công bố trên nền tảng Kaggle [8], tải tự động thông qua thư viện Python kagglehub (mã định danh: masoudnickparvar/brain-tumor-mri-dataset). Bộ dữ liệu gốc gồm tổng cộng 7.200 ảnh được chia sẵn thành hai thư mục độc lập Training (5.600 ảnh) và Testing (1.600 ảnh), mỗi thư mục gồm 4 lớp: notumor, glioma, meningioma và pituitary.",
    )
    add_p(
        doc,
        "Để chuyển đổi sang bài toán phân loại nhị phân phục vụ sàng lọc phát hiện khối u, lớp notumor được ánh xạ về nhãn 0 (no), còn ba lớp bệnh lý glioma, meningioma và pituitary được gộp thành nhãn 1 (yes). Quan trọng hơn, nhằm loại bỏ hoàn toàn nguy cơ rò rỉ dữ liệu (Data Leakage) do các ảnh trùng lặp xuất hiện đồng thời ở cả Training và Testing, hệ thống thực hiện quét mã băm MD5 toàn bộ tập Testing trước, sau đó lọc trùng trên tập Training.",
    )

    add_h2(doc, "3.3. Thống kê chi tiết đặc điểm bộ dữ liệu")
    add_p(
        doc,
        "Kết quả thống kê trực tiếp từ script scripts/analyze_dataset.py cho thấy: quá trình lọc MD5 đã phát hiện và loại bỏ 16 ảnh trùng trong tập Testing và 171 ảnh trùng/rò rỉ trong tập Training (tổng cộng loại 187 ảnh). Tập dữ liệu sạch cuối cùng gồm 7.013 ảnh hợp lệ.",
    )

    add_styled_table(
        doc,
        "Bảng 3.1: Thống kê chi tiết kích thước, định dạng và phân bố lớp bộ dữ liệu",
        ["Tập dữ liệu", "Số ảnh hợp lệ", "Lớp 'no'", "Lớp 'yes'", "Width (min–max / TB)", "Height (min–max / TB)", "Định dạng & Kênh gốc"],
        [
            ["Train + Val (85%/15%)", "5.429", "1.281 (23,6%)", "4.148 (76,4%)", "150–1375 / 458,8 px", "168–1446 / 462,2 px", ".jpg (RGB: 3075, L: 2350, RGBA: 3, P: 1)"],
            ["Test độc lập", "1.584", "400 (25,3%)", "1.184 (74,7%)", "150–1149 / 435,2 px", "167–1019 / 438,1 px", ".jpg (RGB: 875, L: 709)"],
            ["Tổng cộng", "7.013", "1.681 (24,0%)", "5.332 (76,0%)", "—", "—", "100% chuẩn hóa về Grayscale 1 kênh"],
        ],
        center_cols={1, 2, 3},
    )

    add_p(
        doc,
        "Từ Bảng 3.1 có thể rút ra ba nhận xét kỹ thuật quan trọng ảnh hưởng trực tiếp tới thiết kế mô hình: (1) Kích thước ảnh gốc rất không đồng nhất (từ 150 px đến hơn 1.400 px), do đó bắt buộc phải có bước cắt ROI hợp lý trước khi resize đồng nhất về 224 × 224; (2) Dữ liệu có sự mất cân bằng lớp rõ rệt (tỷ lệ yes/no xấp xỉ 3,17 : 1), vì vậy cần sử dụng hàm mất mát CrossEntropyLoss có gán trọng số nghịch đảo tần suất lớp (Class Weights) để tránh mô hình thiên lệch về lớp đa số; (3) Kênh màu gốc hỗn hợp giữa RGB và L (Grayscale), nên toàn bộ ảnh được chuyển đồng nhất về ảnh xám 1 kênh.",
    )

    add_figure(doc, DOCS / "class_distribution.png", "Hình 3.1: Phân bố số lượng ảnh theo lớp trên tập Train+Val và tập Test độc lập.", width_in=5.4)
    append_ch3_tumor_types(doc)


def build_chapter_4(doc):
    add_chapter(doc, "CHƯƠNG 4: PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG")

    add_h2(doc, "4.1. Sơ đồ Pipeline tổng thể")
    add_p(
        doc,
        "Hệ thống được thiết kế theo kiến trúc mô-đun hóa gồm 3 giai đoạn nối tiếp nhau: (1) Tiền xử lý ảnh MRI (Cắt ROI não Otsu + Lọc Trung vị 3 × 3 + Cân bằng CLAHE + Chuẩn hóa); (2) Trích xuất đặc trưng và phân loại bằng mạng BrainTumorCNN tự thiết kế; (3) Giải thích vùng nghi ngờ bằng Grad-CAM và xuất kết quả lên Web Demo.",
    )
    add_figure(doc, DOCS / "pipeline_diagram.png", "Hình 4.1: Sơ đồ Pipeline tổng thể hệ thống phát hiện khối u não trên ảnh MRI.", width_in=6.2)

    add_h2(doc, "4.2. Chi tiết quy trình tiền xử lý và tăng cường dữ liệu")
    add_p(doc, "Quy trình tiền xử lý trong scripts/preprocessing.py gồm 3 bước tuần tự:")
    add_bullet(doc, "Làm mờ nhẹ bằng Gaussian 5 × 5, phân ngưỡng nhị phân Otsu để tách hộp sọ khỏi nền đen, chọn contour lớn nhất (yêu cầu diện tích ≥ 5% diện tích ảnh để tránh nhiễu) và cắt sát theo hình chữ nhật bao ngoài cộng thêm lề 8 pixel.", "Bước 1 — Cắt ROI vùng não (crop_brain_roi): ")
    add_bullet(doc, "Áp dụng cv2.medianBlur với kernel 3 × 3 nhằm triệt tiêu nhiễu hạt rời rạc mà vẫn bảo toàn độ sắc nét của ranh giới khối u.", "Bước 2 — Lọc Trung vị 3 × 3 (apply_median_filter): ")
    add_bullet(doc, "Sử dụng cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) để tăng cường tương phản cục bộ giữa mô não và vùng tổn thương.", "Bước 3 — Cân bằng tương phản CLAHE (apply_clahe): ")
    add_p(
        doc,
        "Sau tiền xử lý, ảnh được resize về 224 × 224 và chuẩn hóa tuyến tính về đoạn [-1, 1] theo công thức (x / 255.0 - 0.5) / 0.5. Trong quá trình huấn luyện, tập Train được áp dụng thêm Data Augmentation gồm: lật ngang ngẫu nhiên (p = 0,5), xoay nhẹ trong khoảng [-12°, +12°] và hiệu chỉnh Gamma ngẫu nhiên γ ∈ [0,85; 1,15].",
    )
    add_figure(doc, DOCS / "preprocessing_steps.png", "Hình 4.2: Minh họa trực quan các bước tiền xử lý trên ảnh MRI không u (hàng trên) và có khối u (hàng dưới).", width_in=6.0)

    add_h2(doc, "4.3. Kiến trúc mạng BrainTumorCNN và mô hình đối chứng PlainCNN")
    add_p(
        doc,
        "Mạng BrainTumorCNN (1.248.098 tham số) được thiết kế thuần PyTorch từ đầu, không sử dụng trọng số Pretrained. Kiến trúc gồm một khối Stem giảm kích thước xuống 112 × 112, theo sau bởi 4 tầng ResidualSEBlock mở rộng số kênh lần lượt từ 32 → 64 → 128 → 256. Tại đầu ra Stage 4, kích thước không gian được giữ ở mức 14 × 14 nhằm đảm bảo bản đồ nhiệt Grad-CAM có độ phân giải không gian đủ chi tiết để khoanh vùng chính xác khối u. Thay vì dùng lớp Flatten nối với Linear kích thước lớn dễ gây overfitting, mạng sử dụng Global Average Pooling (AdaptiveAvgPool2d(1)) nén xuống vector 256 chiều, đi qua Dropout(0.3) và lớp Linear(256, 2).",
    )
    add_figure(doc, DOCS / "cnn_architecture_diagram.png", "Hình 4.3: Kiến trúc mạng BrainTumorCNN với ResidualSEBlock và nhánh hook Grad-CAM.", width_in=6.2)

    add_styled_table(
        doc,
        "Bảng 4.1: Kích thước Tensor và cấu hình các tầng trong mạng BrainTumorCNN",
        ["Tầng / Khối", "Thành phần chính", "Kích thước đầu ra", "Ghi chú kỹ thuật"],
        [
            ["Input", "Ảnh MRI xám chuẩn hóa [-1, 1]", "(B, 1, 224, 224)", "1 kênh xám"],
            ["Stem", "Conv2d(1→32, k=3, s=2) + BN + ReLU", "(B, 32, 112, 112)", "Giảm 1/2 độ phân giải"],
            ["Stage 1", "ResidualSEBlock(32→32, s=1)", "(B, 32, 112, 112)", "Skip Connection + SE (r=8)"],
            ["Stage 2", "ResidualSEBlock(32→64, s=2)", "(B, 64, 56, 56)", "Conv 1×1 shortcut giảm chiều"],
            ["Stage 3", "ResidualSEBlock(64→128, s=2)", "(B, 128, 28, 28)", "Trích xuất đặc trưng trung gian"],
            ["Stage 4", "ResidualSEBlock(128→256, s=2)", "(B, 256, 14, 14)", "Tầng đích cho Grad-CAM Hook"],
            ["Head", "AdaptiveAvgPool2d(1) + Dropout(0.3) + Linear(256→2)", "(B, 2)", "Logits 2 lớp (no / yes)"],
        ],
        center_cols={2},
    )

    add_p(
        doc,
        "Để đánh giá khách quan hiệu quả của Residual Connection và SE-Block (Mục 1.4 & 2.4), đồ án xây dựng thêm mô hình đối chứng PlainCNN (1.182.434 tham số) có cùng độ sâu 4 stage và cùng số kênh (32 → 64 → 128 → 256) nhưng loại bỏ hoàn toàn Skip Connection và SE-Block.",
    )

    add_h2(doc, "4.4. Mô tả thuật toán và Pseudo-code các thành phần cốt lõi")
    add_code_block(
        doc,
        "Thuật toán 4.1: Lọc trùng dữ liệu theo mã băm MD5 chống Data Leakage",
        [
            "Input : Thư mục Test T_dir, Thư mục Train R_dir",
            "Output: Danh sách ảnh sạch (X_test, Y_test), (X_train, Y_train)",
            "1. Khởi tạo tập rỗng SeenHashes <- {}",
            "2. For mỗi ảnh p trong T_dir:",
            "3.     h <- MD5(read_bytes(p))",
            "4.     If h not in SeenHashes: thêm h vào SeenHashes; thêm (p, label(p)) vào Test",
            "5. For mỗi ảnh p trong R_dir:",
            "6.     h <- MD5(read_bytes(p))",
            "7.     If h not in SeenHashes: thêm h vào SeenHashes; thêm (p, label(p)) vào Train",
            "8. Chia Train thành Train_sub (85%) và Val_sub (15%) theo phương pháp Stratified",
        ],
    )

    add_code_block(
        doc,
        "Thuật toán 4.2: Tiền xử lý ảnh MRI (Crop ROI + Median 3×3 + CLAHE)",
        [
            "Input : Ảnh MRI mức xám G",
            "Output: Ảnh đã tiền xử lý G_out",
            "1. G_blur <- GaussianBlur(G, kernel=5x5)",
            "2. Mask <- OtsuThreshold(G_blur)",
            "3. C <- argmax_{c in Contours(Mask)} Area(c)",
            "4. If Area(C) >= 0.05 * Area(G):",
            "5.     (x, y, w, h) <- BoundingRect(C)",
            "6.     G <- Crop(G, [y-8 : y+h+8, x-8 : x+w+8])",
            "7. G_med <- MedianFilter(G, kernel=3x3)",
            "8. G_out <- CLAHE(G_med, clipLimit=2.0, tileGrid=8x8)",
            "9. Return G_out",
        ],
    )

    add_code_block(
        doc,
        "Thuật toán 4.3: Tính bản đồ nhiệt Grad-CAM thuần PyTorch",
        [
            "Input : Ảnh chuẩn hóa X (1x1x224x224), Mô hình M, Tầng đích L = M.stage4",
            "Output: Heatmap H (224x224), Nhãn c*, Độ tin cậy p*",
            "1. Gắn Forward Hook lưu A = L(X) và Backward Hook lưu dY/dA",
            "2. logits <- M(X); probs <- Softmax(logits)",
            "3. c* <- argmax(probs); p* <- probs[c*]",
            "4. Thực hiện lan truyền ngược logits[c*].backward() để thu gradient G = d(logits[c*])/dA",
            "5. w_k <- Mean_{i,j}(G[:, k, i, j])   // Global Average Pooling theo không gian 14x14",
            "6. Cam <- ReLU( sum_k (w_k * A[:, k, :, :]) )",
            "7. Chuẩn hóa Cam về [0, 1] và nội suy Bicubic lên (224, 224)",
            "8. Return Cam, c*, p*",
        ],
    )

    add_h2(doc, "4.5. Kiến trúc mở rộng U-Net cho bài toán Segmentation")
    add_p(
        doc,
        "Để chuẩn bị sẵn sàng cho hướng phát triển tách vùng khối u theo từng pixel (Semantic Segmentation), tệp models/unet_model.py cài đặt mạng U-Net thuần PyTorch với 3 tầng Encoder (32 → 64 → 128 kênh), Bottleneck 256 kênh và 3 tầng Decoder dùng ConvTranspose2d kèm Skip Connection nối từ Encoder sang Decoder. Do bộ dữ liệu hiện tại chỉ cung cấp nhãn cấp độ ảnh (image-level label), phần Segmentation được định hướng tích hợp khi bổ sung bộ dữ liệu có ground-truth mask như LGG MRI Segmentation hoặc BraTS.",
    )
    append_ch4_details(doc)


def build_chapter_5(doc):
    add_chapter(doc, "CHƯƠNG 5: THÍ NGHIỆM, KẾT QUẢ VÀ SO SÁNH")

    add_h2(doc, "5.1. Cấu hình môi trường và siêu tham số huấn luyện")
    add_p(
        doc,
        "Quá trình huấn luyện các mô hình học sâu được thực hiện trên GPU NVIDIA Tesla T4 (Google Colab, PyTorch 2.14.1+cu130) thông qua hai notebook train_colab.ipynb và ablation_colab.ipynb, trong khi quá trình kiểm thử suy luận, Baseline truyền thống và đánh giá độ bền vững được chạy kiểm chứng trực tiếp trên máy cục bộ (CPU, PyTorch 2.13.0+cpu).",
    )
    add_styled_table(
        doc,
        "Bảng 5.1: Bảng siêu tham số huấn luyện mô hình BrainTumorCNN",
        ["Siêu tham số", "Giá trị cấu hình", "Mục đích lựa chọn"],
        [
            ["Kích thước ảnh đầu vào", "224 × 224 (1 kênh)", "Đủ chi tiết khối u, giữ Stage 4 ở 14 × 14 cho Grad-CAM"],
            ["Batch size", "32", "Cân bằng tốc độ hội tụ và ổn định BatchNorm"],
            ["Số Epoch", "25 (chính thức) / 20 (ablation)", "Đủ hội tụ hoàn toàn khi kết hợp CosineAnnealingLR"],
            ["Optimizer", "AdamW (lr=1e-3, weight_decay=1e-4)", "Tách biệt weight decay giúp giảm overfitting"],
            ["Learning Rate Scheduler", "CosineAnnealingLR (T_max=Epochs)", "Giảm mượt tốc độ học về gần 0 ở các epoch cuối"],
            ["Hàm mất mát", "CrossEntropyLoss (Class Weights)", "Xử lý mất cân bằng giữa lớp no (24%) và yes (76%)"],
        ],
        center_cols={1},
    )

    add_h2(doc, "5.2. Quá trình hội tụ và kết quả trên tập Test độc lập")
    add_p(
        doc,
        "Trong quá trình huấn luyện 25 epoch trên Tesla T4 (~18 giây/epoch, tổng thời gian ~8,5 phút), hàm mất mát trên tập Train giảm đều từ 0,2813 (Epoch 1) xuống 0,0179 (Epoch 25), đồng thời Val Accuracy tăng từ 94,11% lên đỉnh 99,02% tại Epoch 24 và 25. Bảng 5.2 trích lục đầy đủ nhật ký huấn luyện từ docs/training_history.csv.",
    )

    hist_rows = []
    hist_path = DOCS / "training_history.csv"
    if hist_path.exists():
        with hist_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                hist_rows.append([
                    row["epoch"],
                    f"{float(row['train_loss']):.4f}",
                    f"{float(row['train_acc'])*100:.2f}%",
                    f"{float(row['val_loss']):.4f}",
                    f"{float(row['val_acc'])*100:.2f}%",
                    f"{float(row['lr']):.6f}",
                    f"{row['time_sec']}s",
                ])
    add_styled_table(
        doc,
        "Bảng 5.2: Nhật ký Loss và Accuracy qua 25 Epoch huấn luyện trên Tesla T4",
        ["Epoch", "Train Loss", "Train Acc", "Val Loss", "Val Acc", "Learning Rate", "Thời gian"],
        hist_rows,
        center_cols={0, 1, 2, 3, 4, 5, 6},
    )

    add_figure(doc, DOCS / "training_curves.png", "Hình 5.1: Đường cong hội tụ Loss và Accuracy trên tập Train và Validation qua 25 Epoch.", width_in=5.8)

    add_p(
        doc,
        "Khi đánh giá mô hình tốt nhất (Epoch 25) trên toàn bộ 1.584 ảnh của tập Test độc lập, hệ thống đạt Accuracy 96,65% (kiểm chứng cục bộ) / 96,59% (trên Colab), Precision lớp có u đạt 100,00%, Recall đạt 95,52%, F1-score đạt 97,71% và ROC-AUC đạt 0,9966. Quan sát ma trận nhầm lẫn tại Hình 5.2 cho thấy mô hình nhận diện chính xác tuyệt đối 400/400 ảnh không có khối u (0 ca báo động giả — False Positive), và nhận diện đúng 1.130/1.184 ảnh có khối u (54 ca bỏ sót — False Negative).",
    )
    add_figure(doc, DOCS / "confusion_matrix.png", "Hình 5.2: Ma trận nhầm lẫn (Confusion Matrix) trên 1.584 ảnh Test độc lập.", width_in=4.4)

    add_h2(doc, "5.3. So sánh Baseline truyền thống và thí nghiệm Ablation Study")
    add_p(
        doc,
        "Để chứng minh giá trị của từng thành phần cải tiến (Mục 1.4 & 2.4 trong Phiếu điểm), đồ án tiến hành so sánh trên cùng tập Test độc lập 1.584 ảnh giữa 5 cấu hình: (1) Baseline xử lý ảnh truyền thống dùng đặc trưng Sobel Gradient Orientation 8×8×9 kết hợp Histogram 32 bins (tổng 608 chiều) + bộ phân loại SVM (RBF kernel); (2) PlainCNN (mô hình CNN cơ sở không có Residual và SE-Block); (3) BrainTumorCNN trên ảnh gốc (20 epoch và 25 epoch); (4) BrainTumorCNN kết hợp pipeline tiền xử lý (Crop ROI + Median 3×3 + CLAHE).",
    )

    add_styled_table(
        doc,
        "Bảng 5.3: Bảng tổng hợp so sánh các phương pháp và thí nghiệm Ablation Study (1.584 ảnh Test)",
        ["Mô hình / Cấu hình", "Tham số", "Test Acc", "Precision", "Recall", "F1-score", "ROC-AUC"],
        [
            ["PlainCNN (Raw, 20 ep) [Chưa cải tiến]", "1.182.434", "91,98%", "100,00%", "89,27%", "94,33%", "0,9924"],
            ["BrainTumorCNN (Raw, 20 ep) [+ Residual + SE]", "1.248.098", "96,15%", "100,00%", "94,85%", "97,36%", "0,9964"],
            ["BrainTumorCNN (Raw, 25 ep) [Chính thức]", "1.248.098", "96,65%", "100,00%", "95,52%", "97,71%", "0,9966"],
            ["BrainTumorCNN (Preprocess, 20 ep) [+ ROI+Med+CLAHE]", "1.248.098", "96,84%", "100,00%", "95,78%", "97,84%", "0,9935"],
            ["Classical Baseline (Sobel + Hist + SVM, Preprocess)", "608 chiều", "98,23%", "99,91%", "97,72%", "98,80%", "0,9964"],
        ],
        center_cols={1, 2, 3, 4, 5, 6},
    )

    add_figure(doc, DOCS / "ablation" / "ablation_chart.png", "Hình 5.3: So sánh kết quả Ablation Study giữa PlainCNN, BrainTumorCNN (Raw) và BrainTumorCNN (Preprocess).", width_in=5.5)

    add_p(
        doc,
        "Ba kết luận khoa học quan trọng được rút ra từ Bảng 5.3: Thứ nhất, việc bổ sung Residual Skip Connection và SE-Block giúp Test Accuracy tăng +4,17% (từ 91,98% lên 96,15% ở cùng 20 epoch) và Recall tăng +5,58%, chứng tỏ kiến trúc mới tổng quát hóa tốt hơn hẳn so với PlainCNN. Thứ hai, pipeline tiền xử lý (Crop ROI + Median 3×3 + CLAHE) tiếp tục đẩy Test Accuracy lên 96,84% (vượt qua cả mô hình Raw chạy 25 epoch), giảm thêm số ca bỏ sót khối u. Thứ ba, tuy phương pháp truyền thống Sobel + Histogram + SVM đạt Accuracy rất cao (98,23%) nhờ bộ tiền xử lý chuẩn hóa tốt, nhược điểm cố hữu của nó là không học được biểu diễn không gian đa tầng và không thể sinh bản đồ nhiệt Grad-CAM để hỗ trợ bác sĩ định vị vùng khối u.",
    )

    add_h2(doc, "5.4. Phân tích định tính trường hợp Đúng / Sai và Grad-CAM")
    add_p(
        doc,
        "Hình 5.4 minh họa kết quả Grad-CAM trên các mẫu ảnh MRI có khối u: vùng màu đỏ/vàng (giá trị kích hoạt cao) tập trung bám sát vào khối u sáng bất thường trong nhu mô não, chứng tỏ mô hình đưa ra dự đoán dựa trên đặc trưng bệnh lý thực sự chứ không dựa vào nhiễu nền hay viền hộp sọ.",
    )
    add_figure(doc, DOCS / "gradcam_samples.png", "Hình 5.4: Minh họa bản đồ nhiệt Grad-CAM khoanh vùng khối u trên các ảnh Test dự đoán đúng.", width_in=5.2)

    add_p(
        doc,
        "Hình 5.5 đối chiếu trực tiếp các trường hợp dự đoán Đúng (TP, TN) và các trường hợp dự đoán Sai (FN — bỏ sót khối u). Qua phân tích nguyên nhân các ca thất bại, có ba yếu tố chính dẫn đến 54 ca False Negative: (1) Một số khối u tuyến yên (Pituitary) hoặc u nhỏ nằm ở vùng nền sọ có độ tương phản cường độ sáng rất gần với mô bình thường xung quanh; (2) Sự khác biệt về góc lát cắt hoặc điều kiện chụp giữa một số ảnh trong tập Testing so với phân bố chủ đạo của tập Training; (3) Ảnh không qua bước tiền xử lý CLAHE bị chênh lệch độ sáng khiến đặc trưng biên khối u bị suy giảm.",
    )
    add_figure(doc, DOCS / "correct_vs_error_cases.png", "Hình 5.5: So sánh định tính các trường hợp dự đoán Đúng (TP/TN) và Sai (FN) kèm Grad-CAM.", width_in=5.2)

    add_h2(doc, "5.5. Đánh giá độ bền vững dưới điều kiện suy giảm chất lượng ảnh")
    add_p(
        doc,
        "Theo yêu cầu Mục 2.5 của Phiếu điểm, hệ thống được kiểm thử độ bền vững trên toàn bộ 1.584 ảnh Test dưới 4 kịch bản biến dạng: nhiễu Gaussian (σ = 15), làm mờ Gaussian Blur (5×5, σ = 1,2), giảm độ sáng (Gamma = 1,4) và tăng độ sáng (Gamma = 0,7).",
    )

    rob_rows = []
    rob_path = DOCS / "robustness_results.csv"
    if rob_path.exists():
        with rob_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rob_rows.append([
                    row["scenario"],
                    f"{float(row['acc'])*100:.2f}%",
                    f"{float(row['prec'])*100:.2f}%",
                    f"{float(row['rec'])*100:.2f}%",
                    f"{float(row['f1'])*100:.2f}%",
                    row["auc"],
                ])
    add_styled_table(
        doc,
        "Bảng 5.4: Kết quả đánh giá độ bền vững của BrainTumorCNN trên tập Test (1.584 ảnh)",
        ["Kịch bản kiểm thử", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        rob_rows,
        center_cols={1, 2, 3, 4, 5},
    )
    add_figure(doc, DOCS / "robustness_chart.png", "Hình 5.6: Biểu đồ độ bền vững của BrainTumorCNN trước nhiễu, làm mờ và biến đổi Gamma.", width_in=5.6)

    add_p(
        doc,
        "Kết quả Bảng 5.4 cho thấy mô hình giữ độ ổn định rất cao trước hiện tượng làm mờ (Accuracy 96,34%, chỉ giảm 0,31%) và thay đổi độ sáng Gamma (93,94%–94,19%, ROC-AUC > 0,990). Riêng với kịch bản nhiễu Gaussian nặng (σ = 15), Accuracy giảm xuống 54,48% dù ROC-AUC vẫn đạt 0,9461 — điều này phản ánh hiện tượng lệch ngưỡng phân loại khi mô hình Raw chưa được lọc nhiễu trước. Đây là minh chứng thực nghiệm thuyết phục cho việc tích hợp bộ lọc Trung vị 3 × 3 trong pipeline tiền xử lý và bổ sung Noise Augmentation ở hướng phát triển tiếp theo.",
    )
    append_ch5_analysis(doc)


def build_chapter_6(doc):
    add_chapter(doc, "CHƯƠNG 6: DEMO ỨNG DỤNG WEB VÀ CÔNG CỤ DÒNG LỆNH")

    add_h2(doc, "6.1. Kiến trúc ứng dụng Web Demo (FastAPI + HTML/JS)")
    add_p(
        doc,
        "Ứng dụng minh họa được triển khai tại app/main.py và app/static/index.html theo mô hình Client–Server nhẹ nhàng bằng FastAPI. Khi khởi động, máy chủ tự động nạp trọng số models/weights/best_brain_tumor_cnn.pth và gắn Hook Grad-CAM vào tầng stage4 của BrainTumorCNN. Điểm nổi bật đáp ứng Mục 1.5 của Phiếu điểm là API /predict không chỉ trả về nhãn dự đoán, độ tin cậy (%) và thời gian xử lý (ms / FPS), mà còn mã hóa Base64 và trả về đồng thời toàn bộ 5 ảnh trung gian của pipeline xử lý:",
    )
    add_bullet(doc, "Ảnh gốc sau khi chuyển sang kênh xám và resize hiển thị (224 × 224).", "1. Ảnh gốc: ")
    add_bullet(doc, "Ảnh sau bước phân ngưỡng Otsu và cắt sát đường bao hộp sọ.", "2. Cắt ROI não: ")
    add_bullet(doc, "Ảnh sau khi khử nhiễu hạt bằng bộ lọc Trung vị 3 × 3.", "3. Lọc Trung vị 3 × 3: ")
    add_bullet(doc, "Ảnh sau bước cân bằng tương phản cục bộ CLAHE.", "4. Cân bằng CLAHE: ")
    add_bullet(doc, "Ảnh nhiệt Grad-CAM chồng lên ảnh MRI với thanh trượt điều chỉnh độ phủ α ∈ [0, 1].", "5. Grad-CAM Overlay: ")

    add_p(
        doc,
        "Thử nghiệm thực tế endpoint /predict trên CPU với ảnh Testing_glioma_Te-gl_1.jpg cho kết quả dự đoán 'Có khối u (Tumor)', độ tin cậy 99,99%, thời gian xử lý trọn vẹn cả tiền xử lý + suy luận + Grad-CAM là 393,8 ms (tương đương ~2,5 FPS trên CPU).",
    )

    add_h2(doc, "6.2. Công cụ dòng lệnh (CLI) và hướng dẫn khởi chạy")
    add_p(doc, "Ngoài giao diện Web, hệ thống cung cấp script scripts/predict.py để kiểm thử nhanh từng ảnh từ terminal và lưu trực tiếp ảnh Grad-CAM ra đĩa:")
    add_code_block(
        doc,
        "Lệnh khởi chạy Web Demo và công cụ CLI",
        [
            "# 1. Khởi chạy Web Demo tại http://127.0.0.1:8000",
            ".\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --port 8000",
            "",
            "# 2. Dự đoán nhanh 1 ảnh MRI từ dòng lệnh và lưu Grad-CAM",
            ".\\.venv\\Scripts\\python.exe -m scripts.predict --image dataset/test/yes/Testing_glioma_Te-gl_1.jpg --save_cam docs/sample_cam.png",
        ],
    )
    append_ch6_api_specs(doc)


def build_chapter_7(doc):
    add_chapter(doc, "CHƯƠNG 7: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")

    add_h2(doc, "7.1. Tổng kết những kết quả đạt được")
    add_p(
        doc,
        "Đồ án đã hoàn thành toàn bộ các mục tiêu đặt ra ban đầu theo đúng tinh thần tự thiết kế và làm chủ thuật toán từ đầu bằng thuần PyTorch. Mạng BrainTumorCNN kết hợp khối Residual và SE-Block cùng quy trình lọc trùng MD5 và tiền xử lý ảnh số (Otsu ROI, Median 3 × 3, CLAHE) đạt hiệu năng cao trên tập Test độc lập 1.584 ảnh (Accuracy 96,65% với ảnh gốc 25 epoch và 96,84% với bản tiền xử lý 20 epoch; ROC-AUC đạt 0,9966). Hệ thống tích hợp thành công cơ chế Grad-CAM tự viết và Web Demo trực quan hiển thị đầy đủ các bước xử lý trung gian.",
    )

    add_h2(doc, "7.2. Hạn chế còn tồn tại")
    add_bullet(doc, "Dữ liệu chỉ gán nhãn mức ảnh (yes/no) nên chưa huấn luyện được mô hình U-Net phân đoạn chính xác ranh giới pixel khối u.", "Hạn chế dữ liệu mặt nạ (Mask): ")
    add_bullet(doc, "Thí nghiệm độ bền vững cho thấy mô hình huấn luyện trên ảnh gốc nhạy cảm với nhiễu Gaussian cường độ cao nếu không bật tiền xử lý lọc nhiễu hoặc bổ sung nhiễu lúc huấn luyện.", "Độ nhạy với nhiễu hạt nặng: ")
    add_bullet(doc, "Bài toán hiện mới dừng ở phân loại nhị phân (Có u / Không u) chứ chưa phân tách chi tiết 3 loại khối u (Glioma, Meningioma, Pituitary).", "Số lượng lớp phân loại: ")

    add_h2(doc, "7.3. Hướng phát triển trong tương lai")
    add_bullet(doc, "Huấn luyện kiến trúc UNet đã cài đặt sẵn trên các bộ dữ liệu có nhãn mask như LGG MRI Segmentation hoặc BraTS để vừa phát hiện vừa đo đạc diện tích/thể tích khối u.", "Mở rộng Segmentation với U-Net: ")
    add_bullet(doc, "Mở rộng đầu ra lớp Classifier lên 4 lớp (Notumor, Glioma, Meningioma, Pituitary) và bổ sung Gaussian Noise Augmentation trong quá trình huấn luyện.", "Phân loại đa lớp & tăng cường khả năng kháng nhiễu: ")
    add_bullet(doc, "Hỗ trợ đọc trực tiếp định dạng ảnh y tế chuẩn DICOM (.dcm) tích hợp vào Web Demo.", "Hỗ trợ định dạng DICOM: ")


def build_chapter_8(doc):
    add_chapter(doc, "CHƯƠNG 8: TÀI LIỆU THAM KHẢO (CHUẨN IEEE)")
    refs = [
        '[1] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. New York, NY, USA: Pearson, 2018.',
        '[2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, 2016, pp. 770–778.',
        '[3] J. Hu, L. Shen, and G. Sun, "Squeeze-and-Excitation Networks," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Salt Lake City, UT, USA, 2018, pp. 7132–7141.',
        '[4] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Venice, Italy, 2017, pp. 618–626.',
        '[5] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in Medical Image Computing and Computer-Assisted Intervention (MICCAI), Munich, Germany, 2015, pp. 234–241.',
        '[6] K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.',
        '[7] N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," IEEE Trans. Syst., Man, Cybern., vol. 9, no. 1, pp. 62–66, Jan. 1979.',
        '[8] M. Nickparvar, "Brain Tumor MRI Dataset," Kaggle, 2021. [Online]. Available: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset',
        '[9] N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," in Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR), San Diego, CA, USA, 2005, pp. 886–893.',
        '[10] C. Cortes and V. Vapnik, "Support-Vector Networks," Machine Learning, vol. 20, no. 3, pp. 273–297, Sep. 1995.',
        '[11] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in Adv. Neural Inf. Process. Syst. (NeurIPS), Vancouver, Canada, 2019, pp. 8024–8035.',
        '[12] S. Ramírez, "FastAPI: High performance, easy to learn, fast to code, ready for production," 2018. [Online]. Available: https://fastapi.tiangolo.com/',
    ]
    for ref in refs:
        add_p(doc, ref)


def main():
    doc = setup_document()
    build_cover_and_front_matter(doc)
    build_chapter_1(doc)
    build_chapter_2(doc)
    build_chapter_3(doc)
    build_chapter_4(doc)
    build_chapter_5(doc)
    build_chapter_6(doc)
    build_chapter_7(doc)
    build_chapter_8(doc)
    doc.save(OUT_DOCX)
    print(f"[Done] Đã tạo báo cáo tại: {OUT_DOCX}")


if __name__ == "__main__":
    main()
