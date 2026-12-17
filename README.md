# NAM-PM · Đối khớp sản phẩm đa phương thức thích nghi nhiễu dữ liệu trong Thương mại điện tử

**Đồ án môn Học máy · Nhóm 14 · Khoa CNTT — Trường ĐH CNTT & Truyền thông (ICTU)**  
**Giảng viên hướng dẫn:** TS. Trần Quang Quý  
**Thành viên:** Lê Thanh An (`DTC235200003`) · Dương Công Lực (`DTC235200479`) · Lê Mạnh Thắng (`DTC235200866`) · Nguyễn Tuấn Vũ (`DTC235200996`)

---

## 1. Giới thiệu bài toán & kiến trúc 3 tầng

Trong thương mại điện tử Việt Nam (Shopee, Lazada, Tiki), cùng một sản phẩm vật lý thường bị đăng tải hỗn độn bởi hàng chục nhà bán hàng với **4 dạng nhiễu thực tế**: ảnh đóng khung banner sale / ảnh mờ / thiếu ảnh, tiêu đề spam từ khóa / cắt ngắn / thiếu chữ, sai lệch ảnh–chữ, và nhiễu nhãn huấn luyện.

Hệ thống **NAM-PM (Noise-Adaptive Multimodal Product Matching)** giải quyết bài toán đối khớp và gom cụm khử trùng lặp qua **3 tầng**:

1. **Tầng 1 — Truy xuất ứng viên & Blocking đa ngữ (`CLIP ViT-B/32` + `mCLIP` căn giữa):** Mã hóa ảnh và tiêu đề tiếng Việt về không gian 512 chiều đã khử dị hướng (`All-but-the-Top` mean-centering), lọc ứng viên trong `< 1 ms` trên kho **1.489 sản phẩm thật Lazada VN**.
2. **Tầng 2 — Cổng thích nghi chất lượng & nhất quán chéo (`QCA-Gate`):** Tính 12 chỉ số chất lượng ảnh/chữ (độ nét Laplacian, độ bão hòa viền banner, tỷ lệ spam, thiếu dữ liệu...) để tự điều chỉnh trọng số `g_img` / `g_txt` và cầu nối chéo `g_cross` theo thời gian thực.
3. **Tầng 3 — Kiểm định thuộc tính SKU & Gom cụm chống bắc cầu (`attribute_verifier.py` + `cluster_engine.py`):** Phân biệt sản phẩm cùng hãng nhưng khác công dụng / mã model / dung tích / màu bao bì (ví dụ `Sunhouse SHD6011` ≠ `SHD6015`, `CeraVe Lotion` ≠ `CeraVe Foaming Cleanser`), đồng thời hỗ trợ **đối khớp phân loại con (Parent–Variant)** giữa trang bán nhiều lựa chọn (`Loại`) và trang bán lẻ.

---

## 2. Kết quả thực nghiệm chính

### Kiểm định chống học vẹt trên 1.489 sản phẩm thật Lazada VN (25.508 cặp, tách sản phẩm 70/15/15)
| Mô hình | Unseen Test AUC *(224 SP chưa từng thấy)* | Unseen Test F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| **NAM-PM VN (`M7_NAM_PM_VN.pt`)** | **0.9648** | **0.8650** | **89.11%** | **84.04%** |
| Naive Fusion VN (`M4_Naive_VN.pt`) | 0.9106 | 0.8212 | — | — |

### Gom cụm khử trùng lặp hàng loạt (Batch Deduplication)
| Bộ kiểm chứng | NAM-PM (QCA-Gate + Tầng 3) | Naive Fusion | Chênh lệch |
|---|---|---|---|
| **33 tin đăng đa sàn hỗn độn có nhiễu** *(Banner + Spam + Thiếu ảnh/chữ)* | **F1 = 100.0% · ARI = 1.000** *(16/16 cụm chuẩn)* | F1 = 74.5% · ARI = 0.732 | **+25.5% F1** |
| **File CSV mẫu 16 dòng** *(Shopee + Lazada + Tiki)* | **Precision = 100.0% · F1 = 94.7% · ARI = 0.943** | F1 = 66.7% · ARI = 0.635 | **+28.1% F1** |

---

## 3. Hướng dẫn cài đặt & chạy nhanh (Windows)

Yêu cầu: **Python 3.10+** (có GPU NVIDIA càng nhanh, hoặc chạy bình thường trên CPU).

### Bước 1: Tải mã nguồn
```bash
git clone https://github.com/ale914065-stack/nhom14.git
cd nhom14
```

### Bước 2: Cài môi trường lần đầu (1 chạm)
- Bấm đúp file **`Cai_Dat_Moi_Truong_Lan_Dau.bat`** (hoặc chạy tay):
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Bước 3: Mở ứng dụng NAM-PM Workbench
- Bấm đúp file **`Mo_App_ThucTe_Nhom14.bat`** (hoặc chạy `.venv\Scripts\python.exe -m src.web_app`).
- Trình duyệt sẽ mở **http://127.0.0.1:8000** với đầy đủ 5 chức năng:
  - **Quét kho 1 sản phẩm:** Dán ảnh `Ctrl+V`, kéo thả ảnh hoặc chọn mẫu góc chụp khác quét 1.489 sản phẩm thật.
  - **Gom cụm & CSV:** Tự gom nhóm tin đăng trùng lặp, xếp giá rẻ nhất, tải file CSV mẫu, tải file `.csv` / `.xlsx` của riêng bạn và xuất kết quả ra Excel (UTF-8 BOM).
  - **So sánh cặp 1-vs-1:** Kiểm chứng `NAM-PM` vs `Naive Fusion`, bảng 12 chỉ số chất lượng và kiểm định xung đột SKU / phân loại con.
  - **Kho Lazada VN:** Duyệt 1.489 sản phẩm thật thuộc 5 ngành hàng.
  - **Tiện ích trình duyệt:** Quản lý sản phẩm bắt trực tiếp từ Shopee / Lazada / Tiki.

*(Ghi chú: Lần đầu chạy trên máy mới, hệ thống tự tải 2 bộ mã hóa `openai/clip-vit-base-patch32` và `sentence-transformers/clip-ViT-B-32-multilingual-v1` từ Hugging Face về cache cục bộ; từ lần thứ 2 khởi động chỉ mất ~4 giây.)*

---

## 4. Cài tiện ích Chrome / Edge (Manifest V3)

1. Mở `chrome://extensions` (Chrome) hoặc `edge://extensions` (Edge) và bật **Developer mode**.
2. Chọn **Load unpacked** và trỏ vào thư mục **`chrome_extension/`** trong dự án.
3. Mở trang sản phẩm hoặc trang tìm kiếm trên **Shopee / Lazada / Tiki** → bấm biểu tượng **NAM-PM** để bắt sản phẩm (tự đọc danh sách `Loại` và lọc sticker `VOUCHER XTRA`), nạp cả trang tìm kiếm, hoặc mở gom cụm ngay.

---

## 5. Cấu trúc thư mục

```text
├── src/
│   ├── models.py                 # Kiến trúc NAM-PM (QCA-Gate) & các mô hình đối chứng M1–M7
│   ├── noise_engine.py           # Bộ sinh nhiễu 4 kênh & trích xuất 12 chỉ số chất lượng
│   ├── attribute_verifier.py     # Tầng 3: Kiểm định thuộc tính SKU, màu bao bì & phân loại con
│   ├── cluster_engine.py         # Gom cụm đồ thị 3 tầng, đọc/xuất CSV & Excel (.xlsx)
│   ├── web_app.py                # Backend FastAPI phục vụ Workbench & Chrome Extension
│   ├── train_and_eval.py         # Huấn luyện & thực nghiệm 7 mô hình (báo cáo khoa học)
│   ├── train_vn_workbench.py     # Thích nghi miền tiếng Việt mCLIP + kiểm định chống học vẹt
│   ├── build_large_vn_dataset.py # Tải 1.489 sản phẩm thật Lazada VN từ Hugging Face
│   └── demo_app.py               # Bản demo Gradio cổ điển (mở bằng Mo_Demo_Nhom14.bat)
├── web_ui/                       # Giao diện Web Workbench (HTML/CSS/JS, chuẩn thiết kế unslop)
├── chrome_extension/             # Tiện ích Chrome/Edge Manifest V3
├── checkpoints/                  # Trọng số đã huấn luyện sẵn (M7_NAM_PM_Full, M7_NAM_PM_VN...)
├── data/vn_lazada/               # 1.489 sản phẩm thật Lazada VN (2.978 ảnh + chỉ mục vector)
├── report_latex/                 # Báo cáo khoa học LaTeX đầy đủ (main.pdf, 36 trích dẫn IEEE)
├── presentation/                 # Slide thuyết trình ICTU & kịch bản hỏi đáp Q&A
├── report/                       # Báo cáo duyệt tiến độ 5 giai đoạn (.docx / .md)
├── figures/                      # Biểu đồ thực nghiệm độ phân giải cao
└── results/                      # Số liệu thực nghiệm JSON/CSV (gồm vn_workbench_eval.json)
```

---

## 6. Ghi nhận nguồn mở

- Giao diện Web Workbench áp dụng nguyên tắc thiết kế tối giản từ **[unslop](https://github.com/heydamir/unslop)** (*by Damir Sokolovsky `@heydamir`, CC BY 4.0*).
- Tập sản phẩm mẫu tiếng Việt trích xuất từ bộ dữ liệu công khai `trucmtnguyen/multimodal-product-reviews-lazada` trên Hugging Face.
