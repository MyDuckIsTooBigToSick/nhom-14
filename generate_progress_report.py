"""Generate a detailed Stage-by-Stage Progress Review Report (Markdown + Word .docx)
for Group 14 (ICTU Machine Learning Course — TS. Trần Quang Quý).
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Cm, Inches, Pt, RGBColor

from src.config import FIGURES_DIR, REPORT_DIR


def _set_bg(cell, hex_color: str) -> None:
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _add_table(doc: Document, headers: List[str], rows: List[List[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = tbl.rows[0].cells[i]
        c.text = h
        _set_bg(c, "1F4E79")
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
                r.font.size = Pt(9.5)
                r.font.name = "Times New Roman"
    for r_i, row in enumerate(rows):
        bg = "F2F6FA" if r_i % 2 == 1 else "FFFFFF"
        for c_i, val in enumerate(row):
            c = tbl.rows[r_i + 1].cells[c_i]
            c.text = str(val)
            _set_bg(c, bg)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i in (1, 2, 3) else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(9.0)
                    r.font.name = "Times New Roman"
                    if "100%" in str(val):
                        r.bold = True
                        r.font.color.rgb = RGBColor(27, 120, 55)
    doc.add_paragraph()


def build_progress_md() -> str:
    return """# BÁO CÁO DUYỆT TIẾN ĐỘ THỰC HIỆN ĐỀ TÀI THEO CÁC GIAI ĐOẠN

**Trường:** Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) — Khoa Công nghệ Thông tin  
**Học phần:** Học máy  
**Giảng viên hướng dẫn:** TS. Trần Quang Quý  
**Đề tài:** *Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi với nhiễu dữ liệu trong thương mại điện tử* (Kiến trúc đề xuất: **NAM-PM**)  
**Nhóm thực hiện:** Nhóm 14  
- **Lê Thanh An** — MSV: `DTC235200003` (Trưởng nhóm — Kiến trúc mô hình, Huấn luyện & Tổng hợp LaTeX)  
- **Dương Công Lực** — MSV: `DTC235200479` (Dữ liệu, Kiểm toán chống rò rỉ & Mô-đun mô phỏng nhiễu TMĐT)  
- **Lê Mạnh Thắng** — MSV: `DTC235200866` (Trích xuất đặc trưng CLIP, Baselines & Stress-Test đa kịch bản)  
- **Nguyễn Tuấn Vũ** — MSV: `DTC235200996` (Đánh giá Lazada VN, Biểu đồ, Web Demo Gradio & Slide thuyết trình)

---

## 1. Bảng tổng hợp tiến độ 5 giai đoạn (Tình trạng chung: 100% Hoàn thành)

| Giai đoạn | Nội dung cốt lõi | Thời gian dự kiến | Minh chứng sản phẩm trong thư mục dự án | Kết quả nghiệm thu (KPI) | Tiến độ |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **GĐ 1** | Khảo sát lý thuyết, thiết lập môi trường GPU & kiểm toán dữ liệu chống rò rỉ | Tuần 1 (Ngày 1–4) | `.venv/`, `requirements.txt`, `src/config.py`, `src/data_prep.py`, `data/pairs_train/val/test.parquet`, `data/eda_summary.json` | 25.860 cặp ABO; phát hiện & loại bỏ 33 mã trùng → **0% data leakage** | **100%** |
| **GĐ 2** | Xây dựng mô-đun mô phỏng nhiễu TMĐT & trích xuất đặc trưng CLIP trên GPU | Tuần 1 (Ngày 5–7) | `src/noise_engine.py`, `src/feature_extractor.py`, `data/cache/*.npz`, `figures/fig1_eda_dataset.png`, `figures/fig2_noise_examples.png` | 4 nhóm nhiễu trên ảnh/chữ gốc + 12 tín hiệu chất lượng; trích xuất xong trong 680s trên RTX 4050 | **100%** |
| **GĐ 3** | Thiết kế kiến trúc **NAM-PM** & huấn luyện chuỗi 8 mô hình so sánh | Tuần 2 (Ngày 8–11) | `src/models.py`, `src/train_and_eval.py`, `checkpoints/M7_NAM_PM_Full.pt`, `checkpoints/M4_*.pt`, `results/clean_benchmark.csv` | NAM-PM đạt **F1 = 0,9643** (`AUC = 0,9926`, 95% CI `[0,9599; 0,9681]`), trễ `0,007 ms`/cặp | **100%** |
| **GĐ 4** | Stress-Test nhiễu đầu vào (0–50%), nhiễu nhãn (0–30%), Lazada VN 2024 & phân tích lỗi | Tuần 2 (Ngày 12–15) | `src/eval_vn_lazada.py`, `data/vn_lazada/` (200 SP, 400 cặp), `results/*.csv`, `figures/fig3..fig9.png`, `figures/nampm_architecture.png` | Mix 50%: **0,9458 (+6,23%)**; Spam SEO: **+30,02%**; Nhiễu nhãn 30%: **0,9233**; Lazada VN Zero-Shot: **AUC 0,9099** | **100%** |
| **GĐ 5** | Đóng gói Web Demo Shopee/Lazada, Báo cáo chuẩn LaTeX ICTU & Slide thuyết trình | Tuần 3 (Ngày 16–21) | `src/demo_app.py`, `Mo_Demo_Nhom14.bat`, `report_latex/main.tex` & `main.pdf`, `presentation/ThuyetTrinh_Nhom14_NAM_PM.pptx`, 2 gói ZIP | Demo 3 Tab hoạt động trực tuyến; Báo cáo LaTeX chuẩn mẫu Khoa CNTT ICTU + 16 Slide ICTU + Q&A | **100%** |

---

## 2. Chi tiết nội dung nghiệm thu từng giai đoạn

### Giai đoạn 1: Khảo sát bài toán, Thiết lập môi trường & Kiểm toán dữ liệu
- **Công việc đã thực hiện:**
  - Nghiên cứu 12 tài liệu khoa học nền tảng chuẩn IEEE (CLIP, Amazon Berkeley Objects, Gated Multimodal Units, Trusted Multi-View Classification, Symmetric Cross-Entropy, Co-teaching, Multilingual Knowledge Distillation).
  - Thiết lập môi trường ảo Python 3.10.11 cô lập (`.venv`) cài đặt PyTorch 2.6.0+cu124 khai thác GPU **NVIDIA GeForce RTX 4050 (6 GB VRAM)**.
  - Tải bộ dữ liệu chuẩn **Amazon Berkeley Objects (`bpiwowar/abo-matching`)** gồm 20.000 sản phẩm thuộc 222 danh mục.
  - Thực thi kiểm toán tự động phát hiện dữ liệu khuyết và **phát hiện 33 mã sản phẩm (`item_id`) bị trùng giữa tập Train và Test gốc**, tiến hành loại bỏ hoàn toàn trước khi chia tách `16.000 Train / 2.048 Val / 7.812 Test` với **0% giao thoa sản phẩm**.
- **Minh chứng kiểm tra trong thư mục:** `src/data_prep.py`, `data/pairs_train.parquet`, `data/pairs_val.parquet`, `data/pairs_test.parquet`, `data/mau_tap_huan_luyen_100dong.csv`, `data/eda_summary.json`.

### Giai đoạn 2: Xây dựng mô-đun mô phỏng nhiễu TMĐT & Trích xuất đặc trưng GPU
- **Công việc đã thực hiện:**
  - Thiết kế `src/noise_engine.py` mô phỏng trung thực 4 loại nhiễu TMĐT tác động trực tiếp lên ảnh RGB gốc và văn bản gốc:
    - *Nhiễu ảnh:* Làm mờ Gaussian + nhiễu cảm biến (`blur`), dán khung/banner khuyến mãi Shopee/LazMall (`banner`), che khuất ngẫu nhiên (`occlusion`), mất ảnh (`missing`).
    - *Nhiễu văn bản:* Xóa từ (`drop`), lỗi chính tả (`typo`), nhồi từ khóa SEO tiếng Anh & tiếng Việt (`spam`), thiếu tiêu đề (`missing`).
    - *Nhiễu nhãn huấn luyện:* Đảo ngược đối xứng/bất đối xứng 10%–30% nhãn tập Train.
  - Xây dựng bộ tính **12 tín hiệu chất lượng nội tại không cần nhãn** (`6` chỉ số ảnh: cờ phẳng, độ nét Laplacian, tương phản, độ bão hòa viền banner, tỷ lệ pixel bão hòa, entropy; `6` chỉ số chữ: cờ trống, độ dài từ/ký tự, tỷ lệ spam SEO, tỷ lệ mã số thông số, độ đa dạng từ vựng).
  - Chạy trích xuất đặc trưng thực tế bằng `openai/clip-vit-base-patch32` trên GPU RTX 4050 cho cả tập sạch và các phiên bản tiêm nhiễu thật, lưu cache chuẩn hóa tại `data/cache/*.npz`.
- **Minh chứng kiểm tra trong thư mục:** `src/noise_engine.py`, `src/feature_extractor.py`, `data/cache/`, `figures/fig1_eda_dataset.png`, `figures/fig2_noise_examples.png`.

### Giai đoạn 3: Thiết kế kiến trúc NAM-PM & Huấn luyện chuỗi 8 mô hình
- **Công việc đã thực hiện:**
  - Thiết kế kiến trúc **NAM-PM** gồm 3 nhánh tương tác chuyên biệt (Ảnh, Văn bản, **Cross-Modal Bridge**), khối cổng thích nghi **QCA-Gate** sinh trọng số tin cậy $(g_{\text{img}}, g_{\text{txt}})$ có khả năng giải thích, hợp nhất phần dư (Residual Logits) và hàm mất mát **NAM-Loss** (`Symmetric Cross-Entropy + Warmup Confidence Re-weighting`).
  - Huấn luyện và so sánh đồng loạt **8 mô hình** trên cùng phân chia dữ liệu cố định, tuân thủ nghiêm ngặt thứ tự trích xuất đặc trưng (*TF-IDF, StandardScaler và ngưỡng tối ưu F1 chỉ khớp trên Train/Val*).
  - Tính khoảng tin cậy thống kê **Bootstrap 95% CI** ($B = 1.000$ lần lấy mẫu lại) trên tập kiểm thử chuẩn `7.812` cặp: **NAM-PM** đạt **F1 = 0,9643** (`[0,9599; 0,9681]`), **ROC-AUC = 0,9926**, vượt `Naive Fusion` (`0,9533`) và `Naive+NoiseAug` (`0,9475`).
- **Minh chứng kiểm tra trong thư mục:** `src/models.py`, `src/train_and_eval.py`, `checkpoints/M7_NAM_PM_Full.pt`, `checkpoints/M4_Naive_Fusion.pt`, `checkpoints/M4b_Naive_Fusion_NoiseAug.pt`, `results/clean_benchmark.csv`, `figures/nampm_architecture.png`, `figures/fig3_clean_benchmark.png`.

### Giai đoạn 4: Stress-Test đa kịch bản, Kiểm thử Lazada Việt Nam 2024 & Phân tích lỗi
- **Công việc đã thực hiện:**
  - **Stress-Test nhiễu đầu vào (0% → 50%):** Ở 50% nhiễu hỗn hợp, NAM-PM giữ F1 = **0,9458** (chỉ giảm 1,85% so với 6,98% của Naive Fusion, vượt **+6,23%**).
  - **Kiểm chứng hành vi tự thích nghi của QCA-Gate:** Khi ảnh bị dán banner KM/mất ảnh, $g_{\text{img}}$ tự hạ còn **17,4%–17,6%**; khi tiêu đề bị Spam SEO/mất tiêu đề, $g_{\text{img}}$ tăng lên **71,0%–91,7%**, giúp NAM-PM vượt Naive Fusion tới **+30,02% F1** (Spam SEO) và **+27,32% F1** (Thiếu tiêu đề).
  - **Stress-Test nhiễu nhãn huấn luyện (0% → 30%):** Ở 30% nhiễu nhãn + 30% nhiễu hỗn hợp đầu vào, NAM-PM (SCE) đạt **0,9233** vs `Naive BCE` **0,8886** (+3,47%).
  - **Kiểm thử Zero-Shot trên dữ liệu thực tế Lazada Việt Nam 2024:** Tải 200 sản phẩm thật (5 ngành hàng, 400 cặp + ảnh thật) từ `trucmtnguyen/multimodal-product-reviews-lazada`, dùng `clip-ViT-B-32-multilingual-v1` cho tiếng Việt → NAM-PM đạt **ROC-AUC = 0,9099** (trong khi Naive Fusion sụp đổ xuống `0,4586`), đạt **F1 = 0,7727 (+10,72%)** dưới kịch bản spam SEO tiếng Việt.
  - Thực hiện phân tích lát cắt theo độ khó cặp (`same_type_same_brand`), top 8 danh mục sản phẩm, đường cong hiệu chuẩn và 4 Case Studies thực tế (bao gồm phân tích trung thực lỗi combo 3 chai vs 1 chai).
- **Minh chứng kiểm tra trong thư mục:** `src/eval_vn_lazada.py`, `data/vn_lazada/`, `results/*.csv`, `results/experiment_details.json`, `figures/fig4..fig9.png`.

### Giai đoạn 5: Đóng gói Web Demo, Báo cáo chuẩn LaTeX ICTU & Tài liệu thuyết trình
- **Công việc đã thực hiện:**
  - Xây dựng ứng dụng **Web Demo Gradio 3 Tab** (`src/demo_app.py`) kèm tệp chạy 1 chạm `Mo_Demo_Nhom14.bat`: kiểm thử trực tiếp sản phẩm Shopee/Lazada tiếng Việt, xem toàn bộ 9 biểu đồ + tải báo cáo, và khu vực nhận góp ý thành viên (`results/team_feedback.json`).
  - Hoàn thiện toàn bộ **Báo cáo LaTeX theo đúng Form mẫu Khoa CNTT – ICTU** (`report_latex/main.tex` biên dịch thành `report_latex/main.pdf`, tuân thủ 100% Checklist 7 hạng mục của TS. Trần Quang Quý).
  - Xây dựng bộ **16 Slide thuyết trình** dựa trực tiếp trên phông chính thức `Phông pp-ictu.pptx` kèm **Kịch bản thuyết trình chi tiết & 10 câu hỏi phản biện Q&A**.
  - Đóng gói 2 bộ file ZIP chia sẻ nhóm (`Gói 1: 38,27 MB`, `Gói 2 kèm cache: 205,45 MB`) cùng hướng dẫn `HUONG_DAN_NHOM_14.txt`.
- **Minh chứng kiểm tra trong thư mục:** `src/demo_app.py`, `Mo_Demo_Nhom14.bat`, `report_latex/main.tex`, `report_latex/main.pdf`, `presentation/ThuyetTrinh_Nhom14_NAM_PM.pptx`, `presentation/Kich_ban_Thuyet_trinh_va_QA.md`, `report/Bao_cao_Duyet_Tien_Do_Nhom14.docx`.

---

## 3. Nhật ký phát hiện và xử lý sự cố kỹ thuật (Engineering Log)

| STT | Sự cố kỹ thuật phát hiện thực tế | Tác động nếu không xử lý | Giải pháp nhóm đã áp dụng và kiểm chứng |
| :---: | :--- | :--- | :--- |
| 1 | Phát hiện **33 mã sản phẩm trùng lặp** giữa tập Train và Test gốc của bộ ABO | Gây rò rỉ dữ liệu, làm tăng ảo điểm F1 trên tập kiểm thử | Viết kiểm tra tự động `assert` trong `src/data_prep.py`, loại triệt để 33 mã trùng trước khi chia tách (đạt 0% giao thoa). |
| 2 | Lỗi truyền sai vị trí tham số `dropout=True (1.0)` trong vòng lặp thí nghiệm nhiễu nhãn ban đầu | Làm sụp đổ bất thường điểm F1 của NAM-PM ở mức 0% nhiễu nhãn | Phát hiện qua đối chiếu chéo bảng số liệu, sửa chuẩn thành tham số định danh (`use_quality_cues=True`) và chạy lại toàn bộ 12 lượt huấn luyện nhiễu nhãn. |
| 3 | Mô hình CLIP gốc thiên về tiếng Anh, hạn chế khi đọc tiêu đề Shopee/Lazada tiếng Việt | Giảm chất lượng khi áp dụng trực tiếp trên sàn TMĐT Việt Nam | Tích hợp `clip-ViT-B-32-multilingual-v1` ánh xạ tiếng Việt vào đúng không gian 512 chiều CLIP và bổ sung từ điển spam SEO tiếng Việt. |
| 4 | Hiện tượng treo tải cache `hf_xet` trên Windows khi khởi chạy Demo ở mạng băng thông thấp | Làm chậm hoặc treo quá trình khởi động ứng dụng Demo | Cấu hình `HF_HUB_DISABLE_XET=1` trong `Mo_Demo_Nhom14.bat` và thêm cơ chế fallback tự động dùng cache CLIP cục bộ giúp Demo khởi chạy trong ~5 giây. |

---

## 4. Danh mục kiểm tra nghiệm thu thư mục bàn giao

- [x] **Form Báo cáo LaTeX chuẩn ICTU (`report_latex/`):** Đầy đủ mã nguồn `.tex`, BibTeX chuẩn IEEE, 10 hình 300 DPI và file biên dịch `main.pdf`.
- [x] **Tập dữ liệu huấn luyện & kiểm thử (`data/`):** Tập ABO (`pairs_train/val/test.parquet` + `.csv` mở Excel + `cache/*.npz`) và tập Lazada Việt Nam 2024 (`data/vn_lazada/` gồm 200 sản phẩm thật & 400 cặp).
- [x] **Ứng dụng Demo vận hành được (`src/demo_app.py`, `Mo_Demo_Nhom14.bat`):** Chạy ổn định cục bộ (`127.0.0.1:7860`) và chia sẻ công khai qua link `.gradio.live`.
- [x] **Tài liệu thuyết trình & duyệt tiến độ (`presentation/`, `report/`):** Bộ 16 slide trên phông chuẩn `Phông pp-ictu.pptx`, kịch bản nói + 10 câu Q&A và Báo cáo duyệt tiến độ 5 giai đoạn (`.md` + `.docx`).
"""


def build_progress_docx() -> Path:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.3)
        sec.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)

    p_hdr = doc.add_paragraph()
    p_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p_hdr.add_run("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG (ICTU)\nKHOA CÔNG NGHỆ THÔNG TIN\n\n")
    r1.bold = True
    r1.font.size = Pt(12)
    r2 = p_hdr.add_run("BÁO CÁO DUYỆT TIẾN ĐỘ THỰC HIỆN ĐỀ TÀI THEO CÁC GIAI ĐOẠN\n")
    r2.bold = True
    r2.font.size = Pt(15)
    r2.font.color.rgb = RGBColor(31, 78, 121)
    r3 = p_hdr.add_run("Học phần: Học máy — Giảng viên hướng dẫn: TS. Trần Quang Quý\n")
    r3.italic = True
    r3.font.size = Pt(11.5)

    _add_table(
        doc,
        ["Thông tin", "Chi tiết"],
        [
            ["Đề tài", "Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi với nhiễu dữ liệu trong thương mại điện tử (NAM-PM)"],
            ["Nhóm thực hiện", "Nhóm 14 (4 thành viên)"],
            ["Thành viên & Phân công", "1. Lê Thanh An (DTC235200003) — Trưởng nhóm, Kiến trúc NAM-PM, Huấn luyện & Báo cáo LaTeX\n2. Dương Công Lực (DTC235200479) — Dữ liệu ABO, Kiểm toán chống rò rỉ & Mô phỏng nhiễu TMĐT\n3. Lê Mạnh Thắng (DTC235200866) — Trích xuất CLIP GPU, Baselines & Stress-Test đa kịch bản\n4. Nguyễn Tuấn Vũ (DTC235200996) — Kiểm thử Lazada VN 2024, Biểu đồ, Web Demo & Slide thuyết trình"],
            ["Trạng thái tổng thể", "100% Hoàn thành (Đã đủ Báo cáo LaTeX + PDF, Demo, Tập dữ liệu, Slide ICTU & Kết quả thực nghiệm thật)"],
        ],
    )

    doc.add_heading("1. BẢNG TỔNG HỢP DUYỆT TIẾN ĐỘ 5 GIAI ĐOẠN", level=1)
    _add_table(
        doc,
        ["GĐ", "Tên giai đoạn & Mục tiêu", "Minh chứng bàn giao trong thư mục dự án", "Chỉ số nghiệm thu (KPI)", "Tiến độ"],
        [
            ["GĐ 1", "Khảo sát lý thuyết, cài đặt môi trường GPU & kiểm toán dữ liệu ABO", ".venv/, requirements.txt, src/data_prep.py, data/pairs_train/val/test.parquet, eda_summary.json", "25.860 cặp ABO; loại 33 mã trùng → 0% rò rỉ dữ liệu", "100%"],
            ["GĐ 2", "Mô phỏng 4 dạng nhiễu TMĐT & trích xuất đặc trưng CLIP trên GPU", "src/noise_engine.py, src/feature_extractor.py, data/cache/*.npz, fig1, fig2", "4 loại nhiễu pixel/text + 12 chỉ số chất lượng; trích xuất 680s trên RTX 4050", "100%"],
            ["GĐ 3", "Thiết kế kiến trúc NAM-PM & huấn luyện 8 mô hình so sánh", "src/models.py, src/train_and_eval.py, checkpoints/*.pt, clean_benchmark.csv, fig3", "NAM-PM đạt F1 = 0,9643 (AUC = 0,9926, 95% CI [0,9599; 0,9681])", "100%"],
            ["GĐ 4", "Stress-Test nhiễu (0–50%, nhãn 0–30%), Lazada VN 2024 & phân tích lỗi", "src/eval_vn_lazada.py, data/vn_lazada/ (400 cặp), results/*.csv, fig4..fig9", "Mix 50%: 0,9458 (+6,23%); Spam SEO: +30,02%; Nhãn 30%: 0,9233; Lazada VN AUC 0,9099", "100%"],
            ["GĐ 5", "Đóng gói Web Demo Shopee/Lazada, Báo cáo LaTeX ICTU & Slide thuyết trình", "src/demo_app.py, Mo_Demo_Nhom14.bat, report_latex/main.tex & main.pdf, presentation/*.pptx", "Demo 3 Tab hoạt động thực tế; Báo cáo LaTeX chuẩn ICTU + 16 Slide + Q&A", "100%"],
        ],
    )

    doc.add_heading("2. CHI TIẾT KẾT QUẢ TỪNG GIAI ĐOẠN", level=1)
    stages = [
        ("Giai đoạn 1 — Khảo sát & Kiểm toán dữ liệu chống rò rỉ (100%)",
         "Nhóm đã tổng hợp 12 tài liệu chuẩn IEEE, thiết lập môi trường PyTorch 2.6 CUDA 12.4 trên GPU RTX 4050 và tải bộ Amazon Berkeley Objects (20.000 sản phẩm, 222 danh mục). Kiểm toán tự động phát hiện và loại bỏ 33 mã sản phẩm trùng lặp giữa tập Train/Test gốc, tạo thành bộ 16.000 Train / 2.048 Val / 7.812 Test hoàn toàn tách biệt (0% giao thoa item_id)."),
        ("Giai đoạn 2 — Mô phỏng nhiễu TMĐT & Trích xuất đặc trưng GPU (100%)",
         "Xây dựng mô-đun noise_engine.py tác động trực tiếp lên ảnh RGB gốc (Blur, Banner khuyến mãi Shopee/LazMall, Occlusion, Missing) và tiêu đề gốc (Drop, Typo, Spam SEO Anh/Việt, Missing), đồng thời trích xuất 12 tín hiệu chất lượng nội tại không cần nhãn và bộ cache vector CLIP ViT-B/32 trên GPU."),
        ("Giai đoạn 3 — Thiết kế NAM-PM & Huấn luyện chuỗi 8 mô hình (100%)",
         "Hiện thực hóa mô hình NAM-PM với 3 nhánh tương tác + Cross-Modal Bridge + QCA-Gate + NAM-Loss (SCE + Warmup Confidence Re-weighting). Huấn luyện công bằng 8 mô hình trên cùng phân chia cố định kèm Bootstrap 95% CI (1.000 lần lấy mẫu). NAM-PM đạt F1 = 0,9643, ROC-AUC = 0,9926, độ trễ 0,007 ms/cặp."),
        ("Giai đoạn 4 — Stress-Test đa kịch bản & Kiểm thử Lazada Việt Nam 2024 (100%)",
         "Kiểm chứng độ suy giảm F1 theo mức nhiễu đầu vào 0%–50%, từng loại nhiễu cụ thể (QCA-Gate tự chuyển trọng số ảnh từ 17,4% khi dính banner lên 91,7% khi mất tiêu đề), nhiễu nhãn 0%–30% và đánh giá Zero-Shot trên 200 sản phẩm thật Lazada Việt Nam 2024 (5 ngành hàng, 400 cặp). Xuất đủ 9 biểu đồ 300 DPI và phân tích 4 Case Studies."),
        ("Giai đoạn 5 — Đóng gói Demo, Báo cáo LaTeX ICTU & Slide thuyết trình (100%)",
         "Hoàn thiện Web Demo Gradio 3 Tab cho phép kiểm thử trực tiếp ảnh/tiêu đề Shopee & Lazada, xem 9 biểu đồ và thu thập góp ý nhóm; hoàn thiện báo cáo LaTeX chuẩn Khoa CNTT ICTU (biên dịch PDF 0 lỗi), bộ 16 slide thuyết trình trên phông chuẩn Phông pp-ictu.pptx cùng kịch bản nói & 10 câu hỏi phản biện."),
    ]
    for title, body in stages:
        p = doc.add_paragraph()
        rt = p.add_run(title + "\n")
        rt.bold = True
        rt.font.color.rgb = RGBColor(15, 44, 89)
        p.add_run(body)

    doc.add_heading("3. NHẬT KÝ XỬ LÝ SỰ CỐ KỸ THUẬT TRONG QUÁ TRÌNH THỰC HIỆN", level=1)
    _add_table(
        doc,
        ["STT", "Sự cố phát hiện", "Cách xử lý và kiểm chứng"],
        [
            ["1", "33 mã sản phẩm trùng giữa Train/Test gốc ABO", "Bổ sung assertion kiểm tra giao thoa tự động trong data_prep.py và loại bỏ hoàn toàn trước khi tách tập (0% leakage)."],
            ["2", "Lỗi vị trí tham số dropout=1.0 trong vòng lặp thí nghiệm nhiễu nhãn", "Phát hiện qua rà soát số liệu bất thường, sửa sang truyền tham số định danh và huấn luyện lại đầy đủ 12 lượt kiểm thử nhiễu nhãn."],
            ["3", "CLIP gốc hạn chế tiếng Việt cho Shopee/Lazada", "Tích hợp bộ mã hóa đa ngôn ngữ clip-ViT-B-32-multilingual-v1 cùng từ điển spam SEO tiếng Việt và kiểm thử trên Lazada VN 2024."],
            ["4", "Treo tải cache hf_xet trên Windows khi mở Demo", "Thiết lập HF_HUB_DISABLE_XET=1 trong Mo_Demo_Nhom14.bat và bổ sung fallback dùng cache cục bộ giúp mở Demo trong ~5 giây."],
        ],
    )

    arch_img = FIGURES_DIR / "nampm_architecture.png"
    if arch_img.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(arch_img), width=Inches(6.0))
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rc = p_cap.add_run("Hình minh họa: Sơ đồ kiến trúc tổng thể mô hình NAM-PM đã hoàn thiện và triển khai.")
        rc.italic = True
        rc.font.size = Pt(9.5)

    out_docx = REPORT_DIR / "Bao_cao_Duyet_Tien_Do_Nhom14.docx"
    doc.save(out_docx)
    return out_docx


def main() -> None:
    md_path = REPORT_DIR / "Bao_cao_Duyet_Tien_Do_Nhom14.md"
    md_path.write_text(build_progress_md(), encoding="utf-8")
    docx_path = build_progress_docx()
    print(f"[ProgressReport] Generated: {md_path}")
    print(f"[ProgressReport] Generated: {docx_path}")


if __name__ == "__main__":
    main()
