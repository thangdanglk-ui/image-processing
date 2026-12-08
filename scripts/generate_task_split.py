from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Cm, Pt, RGBColor

from scripts.report_helpers import (
    DOCS,
    add_styled_table,
    set_cell_margins,
    set_table_borders,
    setup_document,
)

OUT_FILE = DOCS / "Phan_Chia_Cong_Viec_Nhom.docx"


def main():
    doc = setup_document()
    sec = doc.sections[0]
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(1.8)
    sec.bottom_margin = Cm(1.8)

    # Tiêu đề chính
    for text, size, bold, space in [
        ("BẢNG PHÂN CÔNG CÔNG VIỆC ĐỒ ÁN CUỐI KỲ", 14, True, 4),
        ("Môn học: Xử lý ảnh số", 13, True, 2),
        ("Đề tài: Phát hiện khối u não trên ảnh MRI bằng CNN tự xây dựng & Grad-CAM", 13, False, 10),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(0, 0, 0)

    # Bảng thông tin thành viên
    add_styled_table(
        doc,
        "DANH SÁCH THÀNH VIÊN NHÓM",
        ["TV", "Họ và tên", "MSSV"],
        [
            ["1", "Trần Đăng Thắng", "24110333"],
            ["2", "Nguyễn Trung Hải", "24110207"],
        ],
        center_cols={0, 2},
    )

    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note.paragraph_format.space_after = Pt(6)
    rn = p_note.add_run(
        "Tối đa 100 điểm/sinh viên · tối đa 40 điểm/sinh viên ở mỗi mục · tổng thang điểm toàn phiếu 330 điểm · mỗi nội dung chỉ đúng 1 sinh viên trình bày vấn đáp"
    )
    rn.italic = True
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(11)

    # Bảng phân công chi tiết theo đúng Phiếu điểm
    rows = [
        ("1.", "Giải pháp và cài đặt xử lý ảnh: 110 điểm (tối đa 40đ/sinh viên)", "110", "", "", True),
        ("1.1", "Phân tích bài toán, đặc điểm ảnh đầu vào (nguồn ảnh, kích thước, kênh màu, điều kiện chụp) và xây dựng sơ đồ pipeline tổng thể: ảnh đầu vào --> tiền xử lý --> phân đoạn/trích đặc trưng nhận dạng/phân tích --> kết quả đầu ra", "20", "Nguyễn Trung Hải", "", False),
        ("1.2", "Cài đặt các bước tiền xử lý và tăng cường ảnh (khử nhiễu, cân bằng histogram, chuẩn hóa, biến đổi hình học, augmentation…) có minh họa ảnh trước/sau và giải thích lý do chọn kỹ thuật", "20", "Nguyễn Trung Hải", "", False),
        ("1.3", "Cài đặt thành công kỹ thuật/mô hình xử lý ảnh chính của đề tài (lọc, phát hiện biên, phân đoạn, trích đặc trưng, phát hiện/nhận dạng đối tượng, CNN…), giải thích được nguyên lý và tham số quan trọng", "30", "Trần Đăng Thắng", "", False),
        ("1.4", "Đề xuất và triển khai cải tiến so với phương pháp gốc (thêm bước xử lý, thay đổi đặc trưng, tinh chỉnh mô hình, kết hợp phương pháp truyền thống và học sâu…)", "20", "Trần Đăng Thắng", "", False),
        ("1.5", "Xây dựng giao diện/chương trình demo cho phép người dùng nạp ảnh, video hoặc camera, hiển thị kết quả và các ảnh trung gian của từng bước xử lý", "20", "Nguyễn Trung Hải", "", False),
        ("2.", "Thực nghiệm và đánh giá: 110 điểm (tối đa 40đ/sinh viên)", "110", "", "", True),
        ("2.1", "Xây dựng bộ dữ liệu ảnh phù hợp: nguồn, số lượng, gán nhãn, phân chia train/validation/test, thống kê phân bố lớp", "20", "Trần Đăng Thắng", "", False),
        ("2.2", "Thực hiện thực nghiệm và thu thập kết quả bằng độ đo phù hợp với bài toán (PSNR/SSIM, IoU/Dice, Precision/Recall/F1, mAP, Accuracy, tốc độ FPS…)", "25", "Nguyễn Trung Hải", "", False),
        ("2.3", "Phân tích kết quả định lượng và định tính: ma trận nhầm lẫn, ảnh minh họa trường hợp đúng/sai, phân tích nguyên nhân các trường hợp thất bại", "20", "Trần Đăng Thắng", "", False),
        ("2.4", "So sánh với phương pháp tham chiếu (baseline): phương pháp xử lý ảnh truyền thống, mô hình gốc chưa cải tiến hoặc công trình đã công bố", "20", "Trần Đăng Thắng", "", False),
        ("2.5", "Đánh giá độ bền vững và mở rộng: ảnh trong điều kiện khác (ánh sáng, nhiễu, mờ, góc chụp, độ phân giải), bộ dữ liệu khác, hoặc thí nghiệm loại bỏ từng thành phần (ablation)", "25", "Nguyễn Trung Hải", "", False),
        ("3.", "Báo cáo đồ án: 110 điểm (tối đa 40đ/sinh viên)", "110", "", "", True),
        ("3.1", "Báo cáo đầy đủ các nội dung theo yêu cầu (Giới thiệu, Cơ sở lý thuyết xử lý ảnh, Phương pháp đề xuất, Thực nghiệm, Kết luận và hướng phát triển, Tài liệu tham khảo)", "25", "Trần Đăng Thắng", "", False),
        ("3.2", "Nội dung báo cáo thể hiện rõ quá trình khảo sát, xây dựng và đánh giá giải pháp", "20", "Nguyễn Trung Hải", "", False),
        ("3.3", "Hình ảnh minh họa từng bước xử lý, sơ đồ, bảng biểu, thuật toán và kết quả thực nghiệm rõ nét, có đánh số và chú thích đầy đủ", "25", "Trần Đăng Thắng", "", False),
        ("3.4", "Trích dẫn và tài liệu tham khảo đầy đủ, đúng quy cách (IEEE hoặc APA), có trích dẫn trong nội dung", "20", "Nguyễn Trung Hải", "", False),
        ("3.5", "Hình thức trình bày báo cáo đúng quy định và đảm bảo tính học thuật", "20", "Nguyễn Trung Hải", "", False),
        ("", "TỔNG THANG ĐIỂM TOÀN PHIẾU", "330", "", "", True),
    ]

    headers = ["STT", "NỘI DUNG", "THANG ĐIỂM", "SV THỰC HIỆN", "CHỮ KÝ"]
    tbl = doc.add_table(rows=len(rows) + 1, cols=5)
    set_table_borders(tbl)

    widths = [Cm(1.3), Cm(9.5), Cm(1.8), Cm(3.2), Cm(1.8)]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.width = widths[j]
        set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="E8EEF5"/>'))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    for i, (stt, nd, diem, sv, ky, is_sec) in enumerate(rows, start=1):
        vals = [stt, nd, diem, sv, ky]
        for j, val in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.width = widths[j]
            set_cell_margins(cell, top=55, bottom=55, left=80, right=80)
            if is_sec:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F4F6"/>'))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in {0, 2, 3, 4} else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(val)
            r.bold = is_sec
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # Bảng tổng kết
    add_styled_table(
        doc,
        "TỔNG KẾT PHÂN BỔ ĐIỂM",
        ["TV", "Họ và tên", "MSSV", "Mục 1 (≤40)", "Mục 2 (≤40)", "Mục 3 (≤40)", "Tổng kết (≤100)"],
        [
            ["1", "Trần Đăng Thắng", "24110333", "40 (50 thô)", "40 (60 thô)", "40 (50 thô)", "100 (160 thô)"],
            ["2", "Nguyễn Trung Hải", "24110207", "40 (60 thô)", "40 (50 thô)", "40 (60 thô)", "100 (170 thô)"],
        ],
        center_cols={0, 2, 3, 4, 5, 6},
    )

    doc.save(OUT_FILE)
    print(f"[Done] Đã tạo bảng phân công tại: {OUT_FILE}")


if __name__ == "__main__":
    main()
