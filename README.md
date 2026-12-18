# NAM-PM v2 · Đối khớp Sản phẩm Đa phương thức Thích nghi Nhiễu & Tự học Liên tục trong Thương mại Điện tử

**Đồ án môn Học máy · Nhóm 14 · Khoa CNTT — Trường ĐH CNTT & Truyền thông (ICTU)**  
**Giảng viên hướng dẫn:** TS. Trần Quang Quý  
**Thành viên:** Lê Thanh An (`DTC235200003`) · Dương Công Lực (`DTC235200479`) · Lê Mạnh Thắng (`DTC235200866`) · Nguyễn Tuấn Vũ (`DTC235200996`)

---

## Mục lục
1. [Tổng quan bài toán & Kiến trúc NAM-PM v2](#1-tổng-quan-bài-toán--kiến-trúc-nam-pm-v2)
2. [Hướng dẫn dùng nhanh cho cả 4 thành viên (khuyên dùng)](#2-hướng-dẫn-dùng-nhanh-cho-cả-4-thành-viên-khuyên-dùng)
3. [Cài đặt & bật máy chủ (cho máy chính hoặc chạy cục bộ)](#3-cài-đặt--bật-máy-chủ-cho-máy-chính-hoặc-chạy-cục-bộ)
4. [Hướng dẫn sử dụng Tiện ích Shopee/Lazada (`v2.3.0`)](#4-hướng-dẫn-sử-dụng-tiện-ích-shopeelazada-v230)
5. [Hướng dẫn sử dụng Web Workbench (6 chức năng chính)](#5-hướng-dẫn-sử-dụng-web-workbench-6-chức-năng-chính)
6. [Cơ chế Tự học Liên tục, Xuất tập dữ liệu & Đồng bộ đám mây](#6-cơ-chế-tự-học-liên-tục-xuất-tập-dữ-liệu--đồng-bộ-đám-mây)
7. [Kết quả thực nghiệm chính](#7-kết-quả-thực-nghiệm-chính)
8. [Cấu trúc thư mục & Kiểm thử](#8-cấu-trúc-thư-mục--kiểm-thử)

---

## 1. Tổng quan bài toán & Kiến trúc NAM-PM v2

Trên các sàn thương mại điện tử Việt Nam (**Shopee, Lazada, Tiki**), cùng một sản phẩm vật lý thường bị hàng chục shop đăng bán với **4 dạng nhiễu thực tế**: ảnh đóng khung banner khuyến mãi / ảnh mờ / thiếu ảnh, tiêu đề spam từ khóa / cắt ngắn / sai chính tả, sai lệch ảnh–chữ, và sản phẩm cùng hãng nhưng khác dòng/dung tích/phân loại.

Hệ thống **NAM-PM v2 (Noise-Adaptive Multimodal Product Matching v2)** kết hợp 5 thành phần cốt lõi:

1. **Tầng 1 — Truy xuất ứng viên đa phương thức (`CLIP ViT-B/32` + `mCLIP` đa ngữ):** Mã hóa ảnh và tiêu đề tiếng Việt về không gian vector 512 chiều, lọc ứng viên nhanh trên kho **1.495+ sản phẩm thật Lazada VN** kết hợp kho dữ liệu sống (**Live Data Lake**).
2. **Tầng 2 — Đọc chữ bao bì & Tái xếp hạng chéo (`RapidOCR` + `mmarco-mMiniLMv2` Cross-Encoder):** Trích xuất chữ in trên ảnh sản phẩm (`src/packaging_ocr.py`, tự loại bỏ chữ rác banner *Voucher/Freeship*) và tính tương tác chéo mức token (`src/cross_reranker.py`) để chống lỗi nhầm sản phẩm nhìn giống nhau.
3. **Tầng 3 — Cổng thích nghi chất lượng & Hiệu chỉnh bất định (`NAMPMv2` + `QCA-Gate`):** Mạng đối khớp chống học vẹt (`src/models.py`) sử dụng 12 chỉ số chất lượng ảnh/chữ chuẩn hóa theo miền VN (`cue_scalers_vn.npz`), tự điều chỉnh trọng số `g_img` / `g_txt` / `g_cross` kèm **Temperature Scaling** và cảnh báo **OOD (ngoài phân phối)**.
4. **Tầng 4 — Kiểm định thuộc tính SKU & Thương hiệu (`src/attribute_verifier.py`):** Tách triệt để sản phẩm khác hãng (**Brand Verifier**, ví dụ `Mediheal` ≠ `Carmex` / `Vaseline` / `Omi Menturm`) hoặc cùng hãng nhưng khác dòng / model / dung tích / công dụng (`CeraVe Lotion` ≠ `CeraVe Foaming Cleanser`, `Sunhouse SHD6011` ≠ `SHD6015`), đồng thời hỗ trợ khớp linh hoạt nhiều màu/phân loại (`Parent–Variant`).
5. **Tầng 5 — Vòng lặp Tự học Liên tục (`src/continual_learning.py` + `src/cloud_sync.py`):** Lưu không giới hạn các sản phẩm mới vào SQLite (`data/live_lake/lake.db` chế độ `WAL`), tự động gán nhãn cặp huấn luyện bằng Teacher + SKU Audit, tự động huấn luyện nâng cấp mô hình ngầm sau mỗi **+8 cặp mới** có **T0 Replay Buffer + L2 Anchor + Regression Gate** (chống quên kiến thức cũ), và tự đồng bộ trí nhớ lên **Hugging Face Dataset** riêng tư miễn phí.

---

## 2. Hướng dẫn dùng nhanh cho cả 4 thành viên (khuyên dùng)

Hệ thống hỗ trợ chế độ **1 Máy Chủ Chung — 4 Người Dùng Chung (0 đồng, tự động kết nối ngầm, KHÔNG cần dán link thủ công)**.

### A. Dành cho 3 thành viên cùng nhóm (**KHÔNG cần cài Python, KHÔNG cần GPU**)
Chỉ cần làm đúng **1 lần duy nhất**:
1. Tải mã nguồn mới nhất từ GitHub (`git pull` hoặc bấm **Code → Download ZIP** rồi giải nén).
2. Mở trình duyệt Chrome (`chrome://extensions`) hoặc Edge (`edge://extensions`) → bật **Chế độ dành cho nhà phát triển (Developer mode)**.
3. Bấm **Tải tiện ích đã giải nén (Load unpacked)** → chọn thư mục **`chrome_extension/`**. *(Nếu đã cài từ bản trước, chỉ cần bấm nút **Tải lại / Reload ↻** để cập nhật lên bản `v2.3.0`.)*
4. Mở Shopee / Lazada / Tiki và lướt mua sắm bình thường:
   - Tiện ích sẽ **tự động dò địa chỉ máy chủ chung của nhóm qua GitHub** (nhánh `live-endpoint`) và kết nối ngầm — **không cần copy/dán link từ Zalo**.
   - Khi thấy dòng trạng thái màu xanh **`Máy chủ nhóm · NAM-PM v2 (CUDA)`**, mọi thao tác quét shop và lướt xem sản phẩm của cả 4 người đều tự động đổ về chung 1 kho và tự học theo thời gian thực!

### B. Dành cho máy chủ chính (máy có GPU NVIDIA)
- Khi máy chủ đã được cài môi trường (xem Mục 3), mỗi lần mở máy muốn chạy cho cả nhóm chỉ cần **bấm đúp 1 chạm** vào:
  ```text
  Bat_May_Chu_Chung_Cho_Nhom.bat
  ```
- Script (`scripts/start_shared_server.py`) sẽ tự động làm toàn bộ:
  1. Khởi động backend AI `NAM-PM v2` tại cổng `8000` (tự khôi phục & gộp dữ liệu học mới nhất từ đám mây Hugging Face nếu có `.env.cloud`).
  2. Mở đường hầm HTTPS miễn phí (`Cloudflare Quick Tunnel`, không cần tài khoản/thẻ).
  3. **Tự động cập nhật địa chỉ mới lên nhánh `live-endpoint` trên GitHub** để 3 máy kia tự nối sang ngay lập tức mà không cần nhắn tin gửi link!

> **Đổi ca làm máy chủ giữa các thành viên:** Bất kỳ máy nào đã cài `.venv` đều có thể bấm `Bat_May_Chu_Chung_Cho_Nhom.bat` để đứng ra làm máy chủ. Để dùng chung 1 trí nhớ đám mây, chỉ cần đặt file cấu hình riêng tư `.env.cloud` (không đẩy lên GitHub) vào thư mục gốc dự án — hoặc dùng tính năng **Xuất / Gộp gói `.zip`** trong tab **Học liên tục (v2)**.

---

## 3. Cài đặt & bật máy chủ (cho máy chính hoặc chạy cục bộ)

Yêu cầu: **Windows 10/11 + Python 3.10+** (có GPU NVIDIA RTX càng nhanh; máy không có GPU vẫn chạy được trên CPU).

### Bước 1: Tải mã nguồn
```bash
git clone https://github.com/ale914065-stack/nhom14.git
cd nhom14
```

### Bước 2: Cài môi trường lần đầu (1 chạm)
- Bấm đúp file **`Cai_Dat_Moi_Truong_Lan_Dau.bat`** (tự tạo `.venv` và cài toàn bộ thư viện trong `requirements.txt`), hoặc chạy thủ công:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Bước 3: Chọn chế độ chạy
| Nhu cầu | File cần bấm đúp | Ghi chú |
|---|---|---|
| **Mở máy chủ chung cho cả 4 thành viên** | **`Bat_May_Chu_Chung_Cho_Nhom.bat`** | Tạo link HTTPS miễn phí + tự phát ngầm qua GitHub cho 3 bạn kia tự kết nối |
| **Chạy 1 mình trên máy cá nhân** | **`Mo_App_ThucTe_Nhom14.bat`** | Mở Workbench cục bộ tại `http://127.0.0.1:8000` |
| **Mở bản Demo Gradio cổ điển** | **`Mo_Demo_Nhom14.bat`** | Giao diện demo đơn giản phục vụ đối chiếu nhanh |

*(Lần đầu chạy trên máy mới, hệ thống tự tải các trọng số nền `openai/clip-vit-base-patch32`, `clip-ViT-B-32-multilingual-v1`, và `mmarco-mMiniLMv2-L12-H384-v1` từ Hugging Face về cache máy; từ lần sau khởi động chỉ mất ~5 giây.)*

---

## 4. Hướng dẫn sử dụng Tiện ích Shopee/Lazada (`v2.3.0`)

1. **Khi đang ở trang chi tiết 1 sản phẩm Shopee/Lazada:**
   - Bấm biểu tượng **NAM-PM** trên thanh trình duyệt.
   - Mặc định ô *Phân loại* để trống để tìm **tất cả các shop bán đúng sản phẩm đó (đủ mọi màu/option)**; nếu muốn tìm đúng 1 màu cụ thể thì gõ thêm vào ô *Phân loại*.
   - Bấm **`Tìm tất cả shop Shopee`** hoặc **`Tìm trên Lazada`**: tiện ích tự mở trang tìm kiếm và bật sẵn **Bảng nổi (Overlay)** ngay góc phải màn hình Shopee.
2. **Khi đang ở trang tìm kiếm / danh mục Shopee/Lazada:**
   - Bấm biểu tượng **NAM-PM** → tự động quét **hàng chục shop cùng lúc** trên màn hình, lọc sạch chữ rác UI (`Rẻ Vô Địch`, `Đã bán...`), chặn sản phẩm khác hãng và xếp danh sách từ **Giá rẻ nhất** (có gắn nhãn tiết kiệm bao nhiêu tiền).
   - Bấm **`Ghim lên trang`** để kéo bảng danh sách nổi sang góc phải trang Shopee, bấm thẳng vào từng shop để mở mua hoặc bấm **`Quét thêm`** sau khi cuộn trang.
3. **Tự động nạp dữ liệu AI khi lướt:**
   - Công tắc **`Tự nạp dữ liệu AI khi bạn lướt Shopee / Lazada`** ở cuối tiện ích mặc định bật sẵn: chỉ đọc thụ động những trang **chính bạn đang lướt xem** (không crawl ngầm, không gây CAPTCHA) rồi gửi về kho học `Live Data Lake`.
4. **Nút `Máy chủ` (góc trên phải tiện ích):**
   - Bình thường **không cần bấm** vì tiện ích tự dò máy chủ nhóm. Chỉ mở nếu bạn muốn ép thủ công sang 1 địa chỉ riêng (như `http://127.0.0.1:8000` hoặc link khác), hoặc bấm **`Tự tìm máy chủ nhóm`** để khôi phục chế độ tự động.

---

## 5. Hướng dẫn sử dụng Web Workbench (6 chức năng chính)

Truy cập giao diện Web Workbench tại `http://127.0.0.1:8000` (hoặc bấm nút **`Workbench`** trên tiện ích để mở trực tiếp từ máy chủ chung):

1. **Quét kho 1 sản phẩm:** Dán ảnh `Ctrl+V`, kéo thả ảnh hoặc chọn mẫu góc chụp khác để truy xuất top ứng viên và quan sát phản ứng cổng `QCA-Gate` (`g_img`, `g_txt`, `g_cross`).
2. **Gom cụm sản phẩm:** Giao diện tối giản 3 bước với 3 nguồn dữ liệu:
   - *Tin đã bắt từ tiện ích* (có thể tick chọn lọc từng tin),
   - *Dán nhanh danh sách / tải file CSV & Excel* (có nút nạp thử **8 sản phẩm mẫu 1 chạm**),
   - *Bộ mẫu đa sàn có nhiễu* (kiểm chứng trực tiếp `NAM-PM v2` vs `Naive Fusion`).
   - Hỗ trợ lọc theo tab (*Cụm trùng lặp*, *Tin lẻ*, *Cặp khác loại đã chặn*) và xuất kết quả ra Excel `.csv`.
3. **So sánh cặp 1-vs-1:** Đưa trực tiếp 2 sản phẩm A & B (hoặc gửi từ tiện ích bằng nút *Đặt ô A / Đặt ô B*), thử bật các bộ nhiễu ảnh/tiêu đề giả lập để so sánh trực tiếp `NAM-PM v2` với `Naive Fusion`.
4. **Kho Lazada VN:** Duyệt và tìm kiếm trong 1.495+ sản phẩm thật thuộc 5 ngành hàng.
5. **Tiện ích trình duyệt:** Xem lại các sản phẩm đã bắt gần đây từ Shopee/Lazada/Tiki.
6. **Học liên tục (v2):** Trung tâm quản trị vòng lặp tự học, hàng đợi Active Learning, lịch sử phiên bản mô hình, xuất dữ liệu có ngày giờ và đồng bộ gói `.zip`.

---

## 6. Cơ chế Tự học Liên tục, Xuất tập dữ liệu & Đồng bộ đám mây

### Vòng lặp Tự học Tự động (Auto Continual Learning)
- Mỗi khi bạn hoặc thành viên trong nhóm lướt Shopee/Lazada, hệ thống tự động nạp sản phẩm mới vào SQLite (`data/live_lake/lake.db`), chạy Teacher (`Cross-Encoder + SKU/Brand Verifier`) để tự sinh các cặp cùng loại / khác loại có độ tin cậy cao, và đưa các cặp phân vân vào **Hàng đợi xác nhận (Active Learning)**.
- Cứ tích lũy thêm mỗi **+8 cặp mới**, hệ thống **tự động khởi chạy huấn luyện ngầm** trên bản sao độc lập (`copy.deepcopy`):
  - Pha trộn tập dữ liệu mới (`T_new`) với **Bộ đệm hồi tưởng `T0` (`checkpoints/t0_replay_buffer.npz`)** + chuẩn hóa **L2 Weight Anchor** để chống quên kiến thức cũ.
  - Qua cổng kiểm duyệt **Regression Gate**: chỉ khi điểm trên tập gốc `T0` không suy giảm và tập mới `T_new` cải thiện, phiên bản mới mới được lưu vào `checkpoints/M8_NAM_PM_v2_live.pt` và tự động thay nóng vào mô hình đang chạy.

### Xuất tập huấn luyện có Ngày Giờ (phục vụ báo cáo & kiểm chứng)
Trong tab **Học liên tục (v2)** có sẵn 3 nút tải xuống (mã hóa UTF-8 BOM mở chuẩn tiếng Việt trên Excel):
- **Xuất cặp huấn luyện (.csv):** Đầy đủ cột `Thoi_gian_them` (`YYYY-MM-DD HH:MM:SS`), tiêu đề A/B, nhãn, nguồn (`Tự học Teacher` / `Người dùng xác nhận`), độ tin cậy.
- **Xuất kho sản phẩm (.csv):** Danh sách toàn bộ sản phẩm thu thập từ Shopee/Lazada kèm ngày giờ nạp và điểm OOD.
- **Tải toàn bộ gói huấn luyện (.zip):** Gồm cả CSV cặp, CSV sản phẩm, lịch sử phiên bản mô hình, file hướng dẫn `README.txt` và file `05_live_lake_sync.db` (dùng để **Nhập & gộp gói `.zip`** sang máy khác không mất dữ liệu).

### Sao lưu đám mây miễn phí 100% qua Hugging Face Dataset (tùy chọn)
Để trí nhớ tự học không bao giờ mất kể cả khi đổi máy chủ:
1. Tạo 1 tài khoản miễn phí tại `huggingface.co` → tạo **Write Token** (`hf_...`).
2. Tạo file cục bộ `.env.cloud` tại thư mục gốc dự án (file này đã nằm trong `.gitignore`, tuyệt đối không bao giờ bị đẩy lên GitHub):
   ```ini
   HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxx
   HF_STATE_REPO=<ten-tai-khoan>/nampm-nhom14-state
   ```
3. Từ đó, mỗi lần máy chủ bật lên sẽ tự gộp không mất dữ liệu (`merge_from_sqlite_bytes`) từ kho riêng tư đó về, và tự sao lưu ngầm sau mỗi lần có dữ liệu mới hoặc nâng cấp mô hình!

---

## 7. Kết quả thực nghiệm chính

### Kiểm định chống học vẹt trên 1.489 sản phẩm thật Lazada VN (25.508 cặp, tách sản phẩm 70/15/15)
| Mô hình | Unseen Test AUC *(224 SP chưa từng thấy)* | Unseen Test F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| **NAM-PM VN (`M7_NAM_PM_VN.pt`)** | **0.9648** | **0.8650** | **89.11%** | **84.04%** |
| Naive Fusion VN (`M4_Naive_VN.pt`) | 0.9106 | 0.8212 | — | — |

### Gom cụm khử trùng lặp hàng loạt (Batch Deduplication)
| Bộ kiểm chứng | NAM-PM (QCA-Gate + Tầng 3/4) | Naive Fusion | Chênh lệch |
|---|---|---|---|
| **33 tin đăng đa sàn hỗn độn có nhiễu** *(Banner + Spam + Thiếu ảnh/chữ)* | **F1 = 100.0% · ARI = 1.000** *(16/16 cụm chuẩn)* | F1 = 74.5% · ARI = 0.732 | **+25.5% F1** |
| **File CSV mẫu 16 dòng** *(Shopee + Lazada + Tiki)* | **Precision = 100.0% · F1 = 94.7% · ARI = 0.943** | F1 = 66.7% · ARI = 0.635 | **+28.1% F1** |

### Kiểm định bộ lọc thương hiệu, OOD & Học liên tục (NAM-PM v2)
- Kiểm định chéo 64 cặp OOD & xung đột thương hiệu / phân loại (`tests/`): **100% pass**.
- Chu kỳ tự học liên tục thực tế (`auto-cycle` trên Live Data Lake): nâng cấp thành công phiên bản mới trong ~1.6s trên GPU (`T0 AUC: 0.9963 → 0.9968`, không suy giảm kiến thức cũ; `T_new AUC: 0.9423 → 0.9808`).

---

## 8. Cấu trúc thư mục & Kiểm thử

```text
├── Bat_May_Chu_Chung_Cho_Nhom.bat  # Nút 1 chạm bật máy chủ chung cho cả 4 thành viên (tự phát link ngầm)
├── Mo_App_ThucTe_Nhom14.bat        # Nút 1 chạm chạy Workbench cục bộ (cổng 8000)
├── Cai_Dat_Moi_Truong_Lan_Dau.bat  # Nút 1 chạm cài môi trường .venv & thư viện
├── Dockerfile                      # Cấu hình đóng gói Docker sẵn sàng cho triển khai Cloud/VPS
├── src/
│   ├── web_app.py                  # Backend FastAPI phục vụ Workbench, Tiện ích & Tự học liên tục
│   ├── models.py                   # Kiến trúc NAM-PM v2 (QCA-Gate + Temperature Scaling) & M1–M7
│   ├── continual_learning.py       # Live Data Lake SQLite (WAL), Teacher Harvesting, Replay + Regression Gate
│   ├── cloud_sync.py               # Tự động sao lưu & gộp trí nhớ học với Hugging Face Dataset riêng tư
│   ├── attribute_verifier.py       # Kiểm định thuộc tính SKU, Thương hiệu (Brand Verifier) & Phân loại con
│   ├── cross_reranker.py           # Multilingual Cross-Encoder (mmarco-mMiniLMv2) & chuẩn hóa tiêu đề VN
│   ├── packaging_ocr.py            # Trích xuất chữ bao bì ảnh bằng RapidOCR (tự lọc chữ rác banner)
│   ├── cluster_engine.py           # Gom cụm đồ thị chống bắc cầu, đọc/xuất CSV & Excel (.xlsx)
│   ├── noise_engine.py             # Bộ sinh nhiễu 4 kênh & trích xuất 12 chỉ số chất lượng
│   ├── train_v2.py                 # Huấn luyện NAM-PM v2 chống học vẹt + sinh bộ đệm T0 Replay
│   ├── train_and_eval.py           # Thực nghiệm 7 mô hình cho báo cáo khoa học
│   └── demo_app.py                 # Bản demo Gradio cổ điển
├── scripts/
│   ├── start_shared_server.py      # Bật máy chủ chung + Cloudflare Tunnel + tự phát link lên nhánh live-endpoint
│   └── deploy_hf_space.py          # Script đóng gói triển khai Docker Space (nếu dùng tài khoản PRO/Cloud)
├── web_ui/                         # Giao diện Web Workbench (HTML/CSS/JS)
├── chrome_extension/               # Tiện ích Chrome/Edge Manifest V3 (v2.3.0, tự dò máy chủ nhóm)
├── checkpoints/                    # Trọng số huấn luyện sẵn (M8_NAM_PM_v2, M7, M4, t0_replay_buffer...)
├── data/vn_lazada/                 # 1.495 sản phẩm thật Lazada VN (ảnh + chỉ mục vector dựng sẵn)
├── tests/                          # Bộ kiểm thử tự động (pytest) cho SKU, Brand Verifier, OOD & Continual Learning
├── report_latex/                   # Báo cáo khoa học LaTeX đầy đủ (main.pdf, 36 trích dẫn IEEE)
├── presentation/                   # Slide thuyết trình ICTU & kịch bản hỏi đáp Q&A
├── report/                         # Báo cáo duyệt tiến độ 5 giai đoạn (.docx / .md)
├── figures/                        # Biểu đồ thực nghiệm độ phân giải cao
└── results/                        # Số liệu thực nghiệm JSON/CSV
```

### Chạy kiểm thử tự động
```bash
.venv\Scripts\python.exe -m pytest -q
```

---

## Ghi nhận nguồn mở
- Giao diện Web Workbench tham khảo nguyên tắc tối giản từ **[unslop](https://github.com/heydamir/unslop)** (*by Damir Sokolovsky `@heydamir`, CC BY 4.0*).
- Tập dữ liệu sản phẩm tiếng Việt ban đầu trích xuất từ bộ dữ liệu công khai `trucmtnguyen/multimodal-product-reviews-lazada` trên Hugging Face.
