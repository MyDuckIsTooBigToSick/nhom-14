# KỊCH BẢN THUYẾT TRÌNH CHI TIẾT & BỘ CÂU HỎI PHẢN BIỆN (Q&A)

**Đề tài:** Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi với nhiễu dữ liệu trong thương mại điện tử (**NAM-PM**)  
**Nhóm 14 — Học phần Học máy (ICTU 2026) — GVHD: TS. Trần Quang Quý**  
**Tổng thời lượng đề xuất:** 12–14 phút thuyết trình (17 Slide chuẩn phông ICTU, tối giản chữ) + 2–3 phút Demo trực tiếp + Q&A.

---

## PHẦN 1: PHÂN CÔNG THUYẾT TRÌNH 17 SLIDE (4 THÀNH VIÊN)

| Thành viên | Slide phụ trách | Thời lượng | Trọng tâm cần nhấn mạnh |
| :--- | :---: | :---: | :--- |
| **1. Lê Thanh An** (Trưởng nhóm) | Slide 1, 2, 5, 6, 10, 15, 16, 17 | ~5 phút | Mở đầu, kiến trúc **NAM-PM** (QCA-Gate + Bridge + NAM-Loss), biểu đồ đinh Slide 10, bảng tiến độ 5 giai đoạn & kết luận |
| **2. Dương Công Lực** | Slide 3, 4, 7 | ~3 phút | 4 dạng nhiễu TMĐT trên ảnh/chữ gốc, cơ sở lý thuyết CLIP/GMU/SCE, kiểm toán loại bỏ 33 mã trùng (0% rò rỉ) |
| **3. Lê Mạnh Thắng** | Slide 8, 9, 11 | ~3 phút | Benchmark 8 mô hình (95% Bootstrap CI), đường suy giảm nhiễu 0–50% (+6,23%), thí nghiệm nhiễu nhãn 0–30% (+3,47%) |
| **4. Nguyễn Tuấn Vũ** | Slide 12, 13, 14 + **Chạy Demo** | ~3–4 phút | Phân tích lỗi & 4 Case Studies (nhấn mạnh Case 4 combo 3 chai vs 1 chai), kết quả Zero-Shot Lazada VN 2024 & chạy Demo trực tiếp |

---

## PHẦN 2: KỊCH BẢN CHẠY DEMO TRỰC TIẾP (2–3 PHÚT GHI ĐIỂM TUYỆT ĐỐI)

1. **Chuẩn bị trước giờ bảo vệ 5 phút:** Nhấp đúp `Mo_Demo_Nhom14.bat` (mở sẵn tab trình duyệt `http://127.0.0.1:7860`).
2. **Kịch bản Demo 1 — Sản phẩm Lazada Việt Nam + Banner khuyến mãi:**
   - Bấm dòng mẫu 1 (*Chảo chống dính Ultra titanium SUNHOUSE*) → chọn nhiễu Ảnh B = **Banner khuyến mãi Shopee/LazMall**, Tiêu đề B = **Sạch** → bấm **Chạy đối khớp sản phẩm**.
   - Chỉ cho giảng viên xem: Ảnh B thực tế bị che banner đỏ/vàng, nhưng **NAM-PM** dự đoán chính xác **KHỚP (99,9%)** và hiển thị rõ thanh trọng số **QCA-Gate**.
3. **Kịch bản Demo 2 — Mất ảnh hoặc Spam SEO tiếng Việt:**
   - Đổi nhiễu Ảnh B sang **Mất/Lỗi ảnh (Missing)** → bấm chạy lại → chỉ ngay cho thầy thấy thanh **Trọng số nhánh Ảnh (`g_img`) tụt mạnh** và **Trọng số nhánh Văn bản (`g_txt`) tăng vọt** để cứu dự đoán.
   - Tiếp tục đổi Ảnh B về **Sạch** và Tiêu đề B sang **Spam từ khóa SEO tiếng Việt** → bấm chạy lại → thanh trọng số lập tức đảo chiều dồn sang **Ảnh**!
4. **Kịch bản Demo 3 — Xem nhanh Tab 2 & Tab 3:**
   - Mở Tab 2 giới thiệu toàn bộ 9 biểu đồ 300 DPI + nút tải báo cáo, và Tab 3 giới thiệu khu vực ghi nhận góp ý của 4 thành viên.

---

## PHẦN 3: 10 CÂU HỎI PHẢN BIỆN KHÓ CỦA GIẢNG VIÊN & CÁCH TRẢ LỜI CHUẨN

### Câu 1: *Tại sao trên tập sạch ABO, mô hình cổ điển `TF-IDF + LogReg` đạt F1 = 0,9901 cao hơn cả NAM-PM (0,9643)? Vậy cần gì học sâu?*
> **Trả lời chuẩn:** Đây là điểm nhóm đã chủ động phân tích minh bạch ở Chương 4. Trong bộ ABO gốc, tiêu đề vế phải (`right_text`) được tạo bằng cách trích một cửa sổ từ nguyên vẹn từ tiêu đề gốc (`left_text`) nên tỷ lệ trùng khớp từ vựng chính xác trên tập sạch rất cao, cực kỳ có lợi cho TF-IDF. Tuy nhiên, ngoài thực tế sàn Shopee/Lazada, hai shop hiếm khi viết giống nguyên từ vựng, chưa kể tiêu đề bị sai chính tả, spam từ khóa SEO hoặc để trống — khi đó mô hình thuần từ vựng TF-IDF gần như mất hoàn toàn tín hiệu, trong khi **NAM-PM** kết hợp hình ảnh và ngữ nghĩa CLIP vẫn giữ F1 = 0,8925 dưới spam SEO và 0,8748 khi mất hoàn toàn tiêu đề.

### Câu 2: *Làm sao chứng minh NAM-PM thắng `Naive Fusion` là nhờ kiến trúc `QCA-Gate`, chứ không phải chỉ nhờ có thêm dữ liệu tăng cường (Noise Augmentation)?*
> **Trả lời chuẩn:** Nhóm đã thiết kế riêng một mô hình đối chứng kiểm soát là **`M4b_Naive_Fusion_NoiseAug`** — tức dùng đúng kiến trúc ghép nối tĩnh nhưng huấn luyện với **cùng tỷ lệ tăng cường nhiễu 28% ảnh + 28% chữ** hệt như NAM-PM. Kết quả cho thấy trên mọi mức nhiễu, NAM-PM vẫn vượt xa `Naive+NoiseAug`: +3,52% ở 50% nhiễu hỗn hợp (0,9458 vs 0,9106), +8,91% ở Spam SEO (0,8925 vs 0,8034) và +9,13% khi thiếu tiêu đề (0,8748 vs 0,7835). Điều đó chứng minh phần chênh lệch đến trực tiếp từ **QCA-Gate + Cross-Modal Bridge**.

### Câu 3: *Tại sao khi một bên mất hoàn toàn tiêu đề (`txt_missing`), NAM-PM đạt F1 = 0,8748 — cao hơn cả mô hình chuyên dùng ảnh `CLIP Image-Only` (0,8584)?*
> **Trả lời chuẩn:** Vì trong kịch bản thực tế có tính bất đối xứng (một shop đăng thiếu tiêu đề nhưng tin đăng chuẩn đối diện vẫn có đủ ảnh và tiêu đề). Nhờ nhánh **Cross-Modal Bridge** tận dụng không gian ngữ nghĩa chung của CLIP, NAM-PM không chỉ so ảnh với ảnh ($e_{I_1} \leftrightarrow e_{I_2}$) mà còn đối chiếu chéo **ảnh của tin đăng mất chữ với tiêu đề sạch của tin đăng kia** ($e_{I_2} \leftrightarrow e_{T_1}$), mang lại thêm thông tin ngữ nghĩa mà mô hình chỉ dùng ảnh không có.

### Câu 4: *Tại sao phải chia tập Train/Val/Test theo `item_id` thay vì `train_test_split` ngẫu nhiên trên bảng các cặp?*
> **Trả lời chuẩn:** Nếu chia ngẫu nhiên theo cặp, cùng một sản phẩm A có thể xuất hiện trong cặp `(A, B)` ở Train và `(A, C)` ở Test, khiến mô hình học thuộc lòng đặc trưng riêng của sản phẩm A (data leakage) và tạo ra điểm số ảo. Khi kiểm toán bộ ABO gốc, nhóm thậm chí phát hiện 33 `item_id` bị trùng giữa Train/Test công bố ban đầu và đã loại bỏ triệt để để đảm bảo độ giao thoa bằng **0**.

### Câu 5: *12 tín hiệu chất lượng nội tại $q_I, q_T$ có dùng thông tin nhãn hay biết trước loại nhiễu không?*
> **Trả lời chuẩn:** Hoàn toàn **không**. Toàn bộ 6 tín hiệu ảnh (phương sai Laplacian đo độ nét, độ bão hòa dải viền 18% bắt banner, cờ ảnh phẳng, entropy...) và 6 tín hiệu chữ (độ dài, tỷ lệ từ khóa spam, mã số, đa dạng từ) đều tính trực tiếp từ đầu vào thô lúc suy luận với chi phí dưới 1 ms, hoàn toàn không dùng nhãn và không biết trước loại nhiễu. Bộ chuẩn hóa `StandardScaler` cũng chỉ khớp duy nhất trên tập Train.

### Câu 6: *Hàm mất mát `NAM-Loss` chống nhiễu nhãn bằng cơ chế toán học nào?*
> **Trả lời chuẩn:** Kết hợp 2 lớp bảo vệ: (1) **Symmetric Cross-Entropy (SCE)** bổ sung thành phần Reverse Cross-Entropy bị chặn cận trên để hạn chế gradient bùng nổ khi nhãn bị đảo ngược; (2) **Warmup Confidence Re-weighting** tận dụng hiện tượng *early-learning*: sau 4 epoch đầu học quy luật sạch, các mẫu có mất mát vượt xa trung vị mini-batch (nghi ngờ là nhãn sai) bị giảm trọng số theo hàm mũ $w_i = \text{clip}(\exp(-\gamma \max(0, \ell_i - \mu_{\text{med}})), 0{,}15, 1{,}0)$. Kết quả ở 30% nhãn sai + 30% nhiễu đầu vào, NAM-PM giữ F1 = 0,9233 (cao hơn Naive BCE +3,47%).

### Câu 7: *Vì sao khi đánh giá Zero-Shot trên Lazada Việt Nam 2024, ROC-AUC đạt tới 0,91 nhưng F1 chỉ khoảng 0,75–0,77?*
> **Trả lời chuẩn:** Đây là hiện tượng dịch chuyển phân phối xác suất khi chuyển miền Zero-Shot từ tiếng Anh (ABO) sang tiếng Việt (Lazada VN qua `clip-ViT-B-32-multilingual-v1`). ROC-AUC = 0,9099 (so với Naive Fusion sụp xuống 0,4586) chứng tỏ NAM-PM vẫn xếp hạng tách biệt sản phẩm khớp/khác rất tốt; F1 thấp hơn chỉ do nhóm giữ nguyên ngưỡng cố định `0,56` từ tập ABO tiếng Anh mà chưa hiệu chỉnh ngưỡng trên tập tiếng Việt. Trong thực tế chỉ cần vài trăm cặp validation tiếng Việt để hiệu chỉnh ngưỡng hoặc tinh chỉnh nhẹ LoRA là F1 tăng sát ngưỡng ROC-AUC.

### Câu 8: *Nếu CẢ ảnh lẫn tiêu đề của cùng một tin đăng đều bị phá hủy hoàn toàn thì mô hình xử lý thế nào?*
> **Trả lời chuẩn:** Khi cả hai phương thức cùng mất thông tin, đây là giới hạn lý thuyết của mọi mô hình 2 kênh. Hướng giải quyết nhóm đề xuất ở Chương 5 là bổ sung phương thức thứ 3 (thuộc tính bảng: giá bán, mã vạch GTIN, dung tích, thương hiệu) kết hợp ước lượng độ bất định (*Conformal / Evidential*) để tự động chuyển các ca bất định cao cho kiểm duyệt viên.

### Câu 9: *Ca lỗi combo 3 chai vs 1 chai dầu xả (Tình huống 4) giải quyết ra sao?*
> **Trả lời chuẩn:** Biểu diễn toàn cục của CLIP nhạy về loại sản phẩm và thương hiệu nhưng kém nhạy với chữ số đóng gói nhỏ (*"Pack of 3"* vs *"1 chai"*). Cách khắc phục triệt để là kết hợp một mô-đun trích xuất thực thể định lượng từ văn bản/OCR trên ảnh (số lượng, dung tích ml/g, dung lượng GB) thành một đặc trưng chênh lệch số học tường minh đưa vào tầng phân lớp cuối.

### Câu 10: *Mô hình có chạy được trên hệ thống TMĐT hàng triệu sản phẩm theo thời gian thực không?*
> **Trả lời chuẩn:** Hoàn toàn khả thi theo kiến trúc 2 tầng tiêu chuẩn công nghiệp: Tầng 1 lưu sẵn vector CLIP 512 chiều vào cơ sở dữ liệu vector (FAISS) để truy hồi Top-20 ứng viên gần nhất trong vài mili-giây; Tầng 2 chạy **NAM-PM** xếp hạng lại Top-20 ứng viên với độ trễ chỉ **0,007 ms/cặp** (~0,14 ms cho 20 cặp trên GPU), đáp ứng dư sức yêu cầu thời gian thực.
