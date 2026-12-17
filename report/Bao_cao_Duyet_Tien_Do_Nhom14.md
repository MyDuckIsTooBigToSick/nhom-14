# BÁO CÁO DUYỆT TIẾN ĐỘ THỰC HIỆN ĐỀ TÀI THEO CÁC GIAI ĐOẠN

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
