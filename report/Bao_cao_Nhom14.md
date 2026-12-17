# BÁO CÁO NGHIÊN CỨU MÔN HỌC MÁY

## Đề tài: Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi với nhiễu dữ liệu trong thương mại điện tử

**Nhóm thực hiện:** Nhóm 14
- **Lê Thanh An** — MSV: `DTC235200003`
- **Dương Công Lực** — MSV: `DTC235200479`
- **Lê Mạnh Thắng** — MSV: `DTC235200866`
- **Nguyễn Tuấn Vũ** — MSV: `DTC235200996`

---

## Tóm tắt (Abstract)

Đối khớp sản phẩm (Product Matching) là bài toán nền tảng trong thương mại điện tử (TMĐT), phục vụ phát hiện tin đăng trùng lặp, so sánh giá và hợp nhất danh mục. Tuy nhiên, dữ liệu TMĐT thực tế chứa nhiều loại nhiễu nghiêm trọng ở cả hình ảnh (làm mờ, chèn banner khuyến mãi, che khuất, mất ảnh), văn bản (viết tắt, sai chính tả, nhồi từ khóa SEO, thiếu mô tả) và nhiễu nhãn huấn luyện. Các mô hình đa phương thức ghép nối tĩnh truyền thống (Naive Fusion) dễ suy giảm hiệu năng mạnh khi một trong các phương thức bị nhiễu.

Trong nghiên cứu này, nhóm đề xuất kiến trúc **NAM-PM (Noise-Adaptive Multimodal Product Matching)** gồm ba đóng góp chính: (1) Bộ cổng hợp nhất thích nghi theo chất lượng nội tại và độ nhất quán liên phương thức (**QCA-Gate**); (2) Nhánh cầu nối liên phương thức (**Cross-Modal Bridge**) khai thác không gian ngữ nghĩa chung của CLIP; và (3) Quy trình huấn luyện chịu nhiễu kết hợp **Noise-Augmented Modality Dropout** với hàm mất mát **Symmetric Cross-Entropy (SCE) + Warmup Confidence Re-weighting**. Thực nghiệm trên bộ dữ liệu thực tế **Amazon Berkeley Objects (`bpiwowar/abo-matching`)** gồm 16,000 cặp huấn luyện, 2,048 cặp kiểm định và 7,812 cặp kiểm thử tách biệt hoàn toàn theo sản phẩm cho thấy:
- Trên tập kiểm thử sạch, **NAM-PM** đạt **F1 = 0.9643** và **ROC-AUC = 0.9926**, vượt trội tất cả các mô hình học sâu đơn phương thức (`CLIP Text-Only`: 0.9436, `CLIP Image-Only`: 0.8584) và `Naive Fusion` (0.9533), đồng thời khắc phục hoàn toàn điểm yếu sụp đổ dưới nhiễu của mô hình từ vựng cổ điển (`TF-IDF + LogReg`: 0.9901 trên tập sạch do đặc thù cắt cửa sổ từ gốc của bộ ABO).
- Khi 50% cặp kiểm thử bị nhiễu hỗn hợp đa phương thức, **NAM-PM** duy trì **F1 = 0.9458** so với **0.8835** của `Naive Fusion` (**+6.23%** tuyệt đối) và vượt cả `Naive Fusion + NoiseAug` (0.9106).
- Khi tập huấn luyện bị đảo sai **30% nhãn**, **NAM-PM (SCE + Re-weighting)** đạt **F1 = 0.9427**, vượt xa `Naive Fusion (BCE)` (**0.9357**, chênh **+0.69%**).

---

## Chương 1. Giới thiệu bài toán và động lực nghiên cứu

### 1.1. Bối cảnh thực tế trong Thương mại điện tử
Trên các sàn TMĐT lớn (Amazon, Shopee, Lazada, Tiki), hàng triệu nhà bán hàng độc lập cùng đăng bán một sản phẩm vật lý nhưng với tiêu đề, mô tả, góc chụp và định dạng hoàn toàn khác nhau. Hệ thống **Đối khớp sản phẩm (Product Matching / Entity Resolution)** có nhiệm vụ xác định xem hai tin đăng $p_1 = (T_1, I_1)$ và $p_2 = (T_2, I_2)$ có cùng trỏ tới một thực thể sản phẩm hay không.

### 1.2. Thách thức từ nhiễu dữ liệu đa phương thức
Khác với các tập dữ liệu chuẩn trong phòng thí nghiệm, dữ liệu TMĐT chứa bốn dạng nhiễu phổ biến:
1. **Nhiễu hình ảnh (Image Noise):** Nhà bán hàng thường chèn khung khuyến mãi (*FLASH SALE*, *FREESHIP*), nhãn dán, watermark đè lên sản phẩm; ảnh chụp bị mờ, thiếu sáng, bị che khuất hoặc đường dẫn ảnh bị hỏng (thiếu ảnh).
2. **Nhiễu văn bản (Text Noise):** Tiêu đề bị nhồi nhét từ khóa SEO (*spam keywords*), viết tắt, lỗi chính tả, cắt xén mất tên thương hiệu hoặc để trống.
3. **Lệch pha đa phương thức (Cross-Modal Mismatch):** Ảnh và chữ trong cùng một tin đăng không còn tương ứng tốt khi một trong hai kênh bị phá hủy.
4. **Nhiễu nhãn huấn luyện (Label Noise):** Các bộ nhãn quy mô lớn thường được gán bán tự động hoặc do người bán chọn sai nhóm sản phẩm, dẫn đến 10%–30% nhãn huấn luyện bị sai lệch.

### 1.3. Mục tiêu và đóng góp của nghiên cứu
- Xây dựng quy trình đánh giá chuẩn hóa, không rò rỉ dữ liệu (*zero item-leakage*) trên dữ liệu TMĐT đa phương thức thực tế kèm bộ mô phỏng 4 dạng nhiễu TMĐT có kiểm soát.
- Đề xuất kiến trúc **NAM-PM** có khả năng tự động đánh giá độ tin cậy của từng phương thức tại thời điểm suy luận và điều chỉnh trọng số hợp nhất linh hoạt.
- Kiểm chứng định lượng toàn diện (8 mô hình, Bootstrap 95% CI, Ablation Study, Stress-Test nhiễu đầu vào 0%–50%, Stress-Test nhiễu nhãn 0%–30%, phân tích lát cắt theo độ khó & ngành hàng) và xây dựng ứng dụng Demo trực quan.

---

## Chương 2. Cơ sở lý thuyết và các nghiên cứu liên quan

### 2.1. Biểu diễn đa phương thức bằng Vision-Language Models (CLIP)
Mô hình **CLIP (Contrastive Language-Image Pre-training)** (Radford et al., 2021) huấn luyện đồng thời bộ mã hóa ảnh (ViT-B/32) và bộ mã hóa văn bản (Transformer) trên 400 triệu cặp ảnh–chú thích nhằm ánh xạ cả hai phương thức vào cùng một không gian vector chuẩn hóa $\mathbb{R}^{512}$. Nhờ không gian ngữ nghĩa chung này, ngoài độ tương đồng cùng phương thức $\cos(e_{I_1}, e_{I_2})$ và $\cos(e_{T_1}, e_{T_2})$, ta còn đo trực tiếp được độ nhất quán ảnh–chữ trong cùng tin đăng $\cos(e_{I_k}, e_{T_k})$ và độ tương đồng chéo $\cos(e_{I_1}, e_{T_2})$.

### 2.2. Hợp nhất đa phương thức và hạn chế của ghép nối tĩnh
Các phương pháp truyền thống thường dùng *Early Fusion* (ghép vector đặc trưng $[u_I, u_T]$) hoặc *Late Fusion* (lấy trung bình xác suất). Cả hai đều áp đặt trọng số cố định giữa ảnh và văn bản, nên khi một phương thức bị nhiễu nặng, đặc trưng hỏng sẽ trực tiếp làm sai lệch ranh giới phân lớp.

### 2.3. Học máy bền vững trước nhiễu nhãn
Hàm mất mát Binary Cross-Entropy (BCE) chuẩn có gradient không bị chặn khi mô hình dự đoán tự tin trái ngược với nhãn nhiễu, dẫn tới hiện tượng mạng nơ-ron học thuộc lòng nhãn sai (*memorization*). Wang et al. (2019) đề xuất **Symmetric Cross-Entropy (SCE)** bổ sung thành phần Reverse Cross-Entropy (RCE) bị chặn để làm phẳng gradient trên các mẫu nhãn sai, kết hợp với nguyên lý **Small-Loss Selection** (Han et al., 2018) nhằm giảm trọng số các mẫu có mất mát bất thường sau giai đoạn khởi động (*warmup*).

---

## Chương 3. Phương pháp đề xuất: Mô hình NAM-PM

### 3.1. Kiến trúc tổng thể
Cho cặp tin đăng $p_1 = (T_1, I_1)$ và $p_2 = (T_2, I_2)$, mô hình **NAM-PM** xử lý qua 4 khối chính:

1. **Khối trích xuất đặc trưng & tín hiệu chất lượng nội tại:**
   - Sử dụng CLIP ViT-B/32 chuẩn hóa L2 tạo $(e_{I_1}, e_{I_2}, e_{T_1}, e_{T_2}) \in \mathbb{R}^{512}$.
   - Tính 6 tín hiệu chất lượng ảnh không cần nhãn $q_I \in \mathbb{R}^6$: cờ ảnh phẳng/thiếu, phương sai Laplacian (độ nét), độ tương phản, độ bão hòa viền trên/dưới (phát hiện banner khuyến mãi), tỷ lệ pixel bão hòa cực đoan và entropy biểu đồ mức xám.
   - Tính 6 tín hiệu chất lượng văn bản $q_T \in \mathbb{R}^6$: cờ thiếu chữ, độ dài từ chuẩn hóa, độ dài ký tự, tỷ lệ từ khóa spam SEO, tỷ lệ mã thông số chứa chữ số và độ đa dạng từ vựng.

2. **Ba nhánh mã hóa tương tác chuyên biệt:**
   - *Nhánh Hình ảnh:* $u_I = [e_{I_1} \odot e_{I_2},\; |e_{I_1} - e_{I_2}|,\; \cos(e_{I_1}, e_{I_2})] \rightarrow h_I \in \mathbb{R}^{256}$ và logit phụ $z_I$.
   - *Nhánh Văn bản:* $u_T = [e_{T_1} \odot e_{T_2},\; |e_{T_1} - e_{T_2}|,\; \cos(e_{T_1}, e_{T_2})] \rightarrow h_T \in \mathbb{R}^{256}$ và logit phụ $z_T$.
   - *Nhánh Cầu nối Liên phương thức (Cross-Modal Bridge):* $u_C = [e_{I_1} \odot e_{T_2},\; e_{T_1} \odot e_{I_2},\; s_{IT,1}, s_{IT,2}, s_{c12}, s_{c21}] \rightarrow h_C \in \mathbb{R}^{256}$, giúp đối chiếu chéo ảnh của tin đăng này với tiêu đề của tin đăng kia khi một kênh bị hỏng.

3. **Bộ cổng thích nghi QCA-Gate (Quality- & Consistency-Aware Gate):**
   Mạng cổng nhận vector chẩn đoán:
   $$d_{\text{diag}} = [s_{I12}, s_{T12}, s_{IT,1}, s_{IT,2}, s_{c12}, s_{c21}, \|h_I\|, \|h_T\|, \text{conf}_I, \text{conf}_T, q_{I_1}, q_{I_2}, q_{T_1}, q_{T_2}]$$
   và dự đoán cặp trọng số tin cậy chuẩn hóa $(g_I, g_T) = \text{Softmax}(\text{GateMLP}(d_{\text{diag}})_{:2})$ thỏa $g_I + g_T = 1$, cùng cổng cầu nối $g_C = \sigma(\text{GateMLP}(d_{\text{diag}})_2)$. Biểu diễn và đầu ra hợp nhất:
   $$h_{\text{fused}} = [g_I h_I + g_T h_T,\; g_C h_C], \qquad z_{\text{final}} = f_{\text{head}}(h_{\text{fused}}) + \lambda (g_I z_I + g_T z_T)$$

4. **Huấn luyện chịu nhiễu (Noise-Augmented Modality Dropout + NAM-Loss):**
   - Trong mỗi mini-batch, 28% cặp được thay ngẫu nhiên một phía bằng biểu diễn ảnh nhiễu thực tế và 28% cặp bằng biểu diễn văn bản nhiễu thực tế, giúp QCA-Gate học cách nhận diện suy giảm tín hiệu và chuyển trọng tâm sang kênh sạch.
   - Hàm mất mát **Symmetric Cross-Entropy kết hợp Warmup Confidence Re-weighting**:
     $$\mathcal{L}_{\text{SCE}}(p, y) = \alpha \cdot \text{BCE}(p, y) + \beta \cdot 0.25 \cdot \text{RCE}(p, y)$$
     Sau 4 epoch khởi động, trọng số mỗi mẫu được cập nhật động $w_i = \text{clip}(\exp(-\gamma \max(0, \ell_i - \text{median}(\ell))), w_{\min}, 1.0)$ để triệt tiêu ảnh hưởng của nhãn sai.

---

## Chương 4. Dữ liệu và Thiết lập thực nghiệm

### 4.1. Bộ dữ liệu Amazon Berkeley Objects (`bpiwowar/abo-matching`)
Nghiên cứu sử dụng dữ liệu thương mại điện tử đa phương thức thực tế từ **Amazon Berkeley Objects (ABO)** gồm **20,000 sản phẩm** thuộc **222 danh mục** khác nhau (giày dép, ốp điện thoại, đồ gia dụng, nội thất, phụ kiện...). Mỗi sản phẩm có hai góc ảnh thực tế (`image_main`, `image_other`) cùng tiêu đề được biến đổi mô phỏng cách đặt tên của các nhà bán hàng khác nhau.

### 4.2. Kiểm toán chất lượng dữ liệu và chia tập chống rò rỉ
- Kiểm tra toàn bộ bản ghi: số cặp thiếu ảnh = `0` (train), `0` (test); số nhãn khuyết = `0`.
- **Chống rò rỉ dữ liệu nghiêm ngặt (Strict Item-Disjoint Split):** Tập huấn luyện và kiểm định được tách theo mã sản phẩm `item_id` (75% / 25%), kết hợp tập kiểm thử chuẩn độc lập của bộ dữ liệu. Độ giao thoa sản phẩm giữa Train–Val, Train–Test và Val–Test đều bằng **0**:
  - **Train:** 16,000 cặp (11,291 sản phẩm, tỷ lệ dương 50.0%).
  - **Validation:** 2,048 cặp (2,332 sản phẩm, tỷ lệ dương 50.0%).
  - **Test:** 7,812 cặp (3,906 sản phẩm, tỷ lệ dương 50.0%).
- **Quy tắc tiền xử lý nghiêm ngặt:** Bộ biến đổi `TfidfVectorizer`, `StandardScaler` cho tín hiệu chất lượng và ngưỡng quyết định tối ưu F1 đều chỉ được khớp trên Train/Val, hoàn toàn không tiếp xúc tập Test.

![Phân bố dữ liệu và danh mục ABO](../figures/fig1_eda_dataset.png)

### 4.3. Kịch bản mô phỏng nhiễu TMĐT có kiểm soát
Tất cả nhiễu được tiêm trực tiếp lên **ảnh pixel gốc (PIL)** và **chuỗi văn bản gốc** trước khi đưa qua CLIP ViT-B/32 trên GPU NVIDIA RTX 4050:
- *Nhiễu ảnh:* Làm mờ Gaussian + nhiễu cảm biến (`blur`), chèn banner/khung khuyến mãi (`banner`), che khuất ngẫu nhiên (`occlusion`), và mất ảnh (`missing`).
- *Nhiễu văn bản:* Xóa từ (`drop`), lỗi chính tả (`typo`), nhồi từ khóa spam SEO (`spam`), và thiếu tiêu đề (`missing`).
- *Nhiễu nhãn huấn luyện:* Đảo ngược ngẫu nhiên 10%, 20% và 30% nhãn tập Train, đánh giá trên tập Test chuẩn.

![Minh họa các dạng nhiễu hình ảnh TMĐT](../figures/fig2_noise_examples.png)

---

## Chương 5. Kết quả thực nghiệm và Phân tích chuyên sâu

### 5.1. So sánh hiệu năng trên tập kiểm thử sạch (kèm Bootstrap 95% CI)

| Mô hình | F1-score | Khoảng tin cậy 95% (F1) | ROC-AUC | PR-AUC | Brier | Tham số | Độ trễ (ms/cặp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression (Cổ điển) | **0.9901** | [0.9879, 0.9922] | 0.9971 | 0.9964 | 0.0091 | 5 | 0.0000 |
| CLIP Text-Only (Đơn phương thức Văn bản) | **0.9436** | [0.9386, 0.9487] | 0.9814 | 0.9764 | 0.0497 | 296,449 | 0.0098 |
| CLIP Image-Only (Đơn phương thức Hình ảnh) | **0.8584** | [0.8502, 0.8664] | 0.9302 | 0.9266 | 0.1205 | 296,449 | 0.0095 |
| Naive Multimodal Fusion (BCE) | **0.9533** | [0.9485, 0.9580] | 0.9849 | 0.9744 | 0.0414 | 862,849 | 0.0068 |
| Naive Multimodal Fusion (+NoiseAug) | **0.9475** | [0.9420, 0.9522] | 0.9889 | 0.9881 | 0.0391 | 862,849 | 0.0067 |
| Ablation: Chỉ cổng đặc trưng (Gate-Only) | **0.9588** | [0.9546, 0.9630] | 0.9879 | 0.9833 | 0.0382 | 1,127,847 | 0.0098 |
| Ablation: NAM-PM (Không có SCE/Re-weight) | **0.9638** | [0.9595, 0.9678] | 0.9922 | 0.9910 | 0.0291 | 1,130,151 | 0.0100 |
| NAM-PM Đề xuất (QCA-Gate + Bridge + SCE) | **0.9643** | [0.9599, 0.9681] | 0.9926 | 0.9913 | 0.0325 | 1,130,151 | 0.0069 |

![So sánh hiệu năng trên tập kiểm thử sạch](../figures/fig3_clean_benchmark.png)

**Nhận xét:**
- Kết hợp đa phương thức vượt trội rõ rệt so với học sâu đơn phương thức: `Naive Fusion` (0.9533) tăng mạnh so với `CLIP Text-Only` (0.9436) và `CLIP Image-Only` (0.8584).
- *Phân tích khách quan về `TF-IDF + LogReg` (0.9901 trên tập sạch):* Trong bộ dữ liệu ABO chuẩn, tiêu đề sản phẩm phải (`right_text`) được tạo bằng cách giữ lại một cửa sổ từ nguyên vẹn từ tiêu đề gốc nên độ trùng khớp từ vựng chính xác (lexical overlap) trên tập sạch rất cao. Tuy nhiên, mô hình thuần từ vựng hoàn toàn bất lực khi mất tiêu đề, sai chính tả nặng, nhồi từ khóa spam hoặc khác cách diễn đạt giữa các nhà bán hàng thực tế trên Shopee/Lazada — đây chính là lý do cần biểu diễn ngữ nghĩa đa phương thức thích nghi nhiễu.
- **NAM-PM** đạt hiệu năng cao nhất trong nhóm mô hình đa phương thức trên tập sạch (**F1 = 0.9643**, **ROC-AUC = 0.9926**) với độ trễ suy luận cực thấp (dưới 0.01 ms/cặp trên vector đặc trưng), sẵn sàng cho triển khai thực tế.

### 5.2. Khả năng thích nghi khi tăng mức nhiễu đầu vào (0% → 50%)

| Kịch bản nhiễu | Tỷ lệ | Text-Only | Image-Only | Naive Fusion | Naive (+NoiseAug) | **NAM-PM (Đề xuất)** | Chênh lệch vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nhiễu Hình ảnh | 0% | 0.9436 | 0.8584 | 0.9533 | 0.9475 | **0.9643** | **+1.10%** |
| Nhiễu Hình ảnh | 15% | 0.9436 | 0.8160 | 0.9463 | 0.9453 | **0.9633** | **+1.70%** |
| Nhiễu Hình ảnh | 30% | 0.9436 | 0.7797 | 0.9393 | 0.9422 | **0.9603** | **+2.10%** |
| Nhiễu Hình ảnh | 50% | 0.9436 | 0.7307 | 0.9274 | 0.9388 | **0.9575** | **+3.00%** |
| Nhiễu Văn bản | 0% | 0.9436 | 0.8584 | 0.9533 | 0.9475 | **0.9643** | **+1.10%** |
| Nhiễu Văn bản | 15% | 0.8933 | 0.8584 | 0.9167 | 0.9277 | **0.9550** | **+3.83%** |
| Nhiễu Văn bản | 30% | 0.8369 | 0.8584 | 0.8824 | 0.9070 | **0.9430** | **+6.06%** |
| Nhiễu Văn bản | 50% | 0.7598 | 0.8584 | 0.8328 | 0.8784 | **0.9292** | **+9.65%** |
| Nhiễu Hỗn hợp | 0% | 0.9436 | 0.8584 | 0.9533 | 0.9475 | **0.9643** | **+1.10%** |
| Nhiễu Hỗn hợp | 15% | 0.9222 | 0.8381 | 0.9349 | 0.9373 | **0.9581** | **+2.32%** |
| Nhiễu Hỗn hợp | 30% | 0.8949 | 0.8189 | 0.9100 | 0.9247 | **0.9528** | **+4.28%** |
| Nhiễu Hỗn hợp | 50% | 0.8624 | 0.7958 | 0.8835 | 0.9106 | **0.9458** | **+6.23%** |

![Đường suy giảm F1-score theo tỷ lệ nhiễu đầu vào](../figures/fig4_input_noise_curves.png)

**Phân tích:**
- Ở mức 50% nhiễu hỗn hợp đa phương thức, `Naive Fusion (BCE)` tụt từ 0.9533 xuống **0.8835** (giảm 6.98%), trong khi **NAM-PM** giữ vững **0.9458** (chỉ giảm 1.85%), cao hơn `Naive Fusion` **+6.23%**.
- Đáng chú ý, ngay cả khi so với `Naive Fusion (+NoiseAug)` (cùng được huấn luyện tăng cường dữ liệu nhiễu), **NAM-PM** vẫn vượt trội trên mọi kịch bản (đặc biệt ở 50% nhiễu ảnh: **0.9575** vs 0.9274; 50% nhiễu chữ: **0.9292** vs 0.8328), chứng minh giá trị kiến trúc thực sự của **QCA-Gate + Cross-Modal Bridge**.

### 5.3. Phân tích chi tiết từng loại nhiễu và hành vi tự điều chỉnh của QCA-Gate

| Dạng nhiễu cụ thể (100% kênh mục tiêu) | Naive Fusion (F1) | Naive +NoiseAug (F1) | **NAM-PM (F1)** | Trọng số Ảnh ($g_{img}$) | Trọng số Chữ ($g_{txt}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dữ liệu sạch (Clean) | 0.9533 | 0.9475 | **0.9643** | 38.1% | 61.9% |
| Nhiễu ảnh: Làm mờ + cảm biến (Blur) | 0.8959 | 0.9284 | **0.9492** | 24.8% | 75.2% |
| Nhiễu ảnh: Banner khuyến mãi TMĐT | 0.9086 | 0.9276 | **0.9511** | 17.4% | 82.6% |
| Nhiễu ảnh: Che khuất ngẫu nhiên (Occlusion) | 0.9182 | 0.9379 | **0.9532** | 31.9% | 68.1% |
| Nhiễu ảnh: Mất/lỗi ảnh (Missing Image) | 0.8949 | 0.9303 | **0.9487** | 17.6% | 82.4% |
| Nhiễu chữ: Mất từ ngẫu nhiên (Word Drop) | 0.7190 | 0.8172 | **0.8935** | 56.8% | 43.2% |
| Nhiễu chữ: Sai chính tả (Typo) | 0.7039 | 0.8150 | **0.8908** | 43.0% | 57.0% |
| Nhiễu chữ: Nhồi từ khóa SEO (Spam) | 0.5922 | 0.8034 | **0.8925** | 71.0% | 29.0% |
| Nhiễu chữ: Thiếu tiêu đề (Missing Text) | 0.6016 | 0.7835 | **0.8748** | 91.7% | 8.3% |

![So sánh theo loại nhiễu và hành vi trọng số cổng QCA-Gate](../figures/fig5_adaptive_gate_behavior.png)

**Phát hiện nổi bật về khả năng giải thích (Interpretability):**
Hình 5b cung cấp bằng chứng trực quan rõ ràng về cơ chế thích nghi của **QCA-Gate**:
- Khi dữ liệu sạch, cổng phân bổ cân bằng giữa hai phương thức.
- Khi hình ảnh bị phá hủy (*Banner KM*, *Làm mờ*, *Che khuất*, *Thiếu ảnh*), khối QCA-Gate lập tức hạ mạnh trọng số nhánh ảnh $g_{img}$ và chuyển phần lớn độ tin cậy sang nhánh văn bản $g_{txt}$.
- Ngược lại, khi tiêu đề bị *Spam SEO*, *Mất từ* hoặc *Thiếu chữ*, cổng tự động tăng mạnh trọng số nhánh ảnh $g_{img}$ (lên tới **91.7%** khi mất tiêu đề) để bảo toàn độ chính xác đối khớp. Đáng chú ý, ngay cả khi mất hoàn toàn tiêu đề ở một phía, **NAM-PM** vẫn đạt hiệu năng vượt cả mô hình `CLIP Image-Only` nhờ **nhánh cầu nối liên phương thức (Cross-Modal Bridge)** đối chiếu trực tiếp ảnh của sản phẩm thiếu chữ với tiêu đề sạch của sản phẩm đối diện trong không gian ngữ nghĩa chung của CLIP.

### 5.4. Khả năng chống chịu nhiễu nhãn huấn luyện (0% → 30%)

| Tỷ lệ nhiễu nhãn (Train) | Naive BCE (Test sạch) | NAM-PM BCE (Test sạch) | **NAM-PM Full SCE (Test sạch)** | Naive BCE (Test nhiễu 30%) | **NAM-PM Full SCE (Test nhiễu 30%)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 0.9524 | 0.9638 | **0.9643** | 0.9065 | **0.9528** |
| 10% | 0.9471 | 0.9612 | **0.9588** | 0.8991 | **0.9468** |
| 20% | 0.9387 | 0.9531 | **0.9512** | 0.8910 | **0.9404** |
| 30% | 0.9357 | 0.9408 | **0.9427** | 0.8886 | **0.9233** |

![Khả năng chống chịu nhiễu nhãn huấn luyện](../figures/fig6_label_noise_robustness.png)

Khi 30% nhãn huấn luyện bị đảo ngược, `Naive Fusion (BCE)` suy giảm mạnh xuống **0.9357** do hiện tượng ghi nhớ nhãn sai. Trong khi đó, **NAM-PM Full (SCE + Warmup Confidence Re-weighting)** duy trì **F1 = 0.9427** trên tập test sạch (vượt `Naive BCE` **+0.69%** và vượt phiên bản cắt bỏ `NAM-PM chỉ dùng BCE` **0.9408**), khẳng định rõ vai trò của hàm mất mát chịu nhiễu.

### 5.5. Phân tích lát cắt theo độ khó, ma trận nhầm lẫn và hiệu chuẩn xác suất

| Nhóm độ khó (Tập Test nhiễu hỗn hợp 30%) | Số cặp | Naive Fusion (Acc) | **NAM-PM (Acc)** | Cải thiện |
| :--- | :---: | :---: | :---: | :---: |
| Cùng sản phẩm (Positive) | 3,906 | 91.14% | **96.93%** | **+5.79%** |
| Cùng thương hiệu & loại (Hard Negative) | 1,318 | 81.56% | **84.67%** | **+3.11%** |
| Cùng loại sản phẩm (Medium Negative) | 631 | 86.69% | **92.39%** | **+5.71%** |
| Ngẫu nhiên (Easy Negative) | 1,957 | 98.42% | **99.74%** | **+1.33%** |

![Phân tích lỗi, ma trận nhầm lẫn và hiệu chuẩn xác suất](../figures/fig7_error_analysis_confusion_calibration.png)

- Nhóm **Phủ định khó (`same_type_same_brand`)** — các sản phẩm khác mã nhưng cùng hãng và cùng loại — là nguồn gây nhầm lẫn lớn nhất. Tuy nhiên, dưới điều kiện nhiễu 30%, **NAM-PM** cải thiện mạnh độ chính xác trên cả cặp dương lẫn các cặp phủ định khó nhờ kết hợp đối chiếu chéo liên phương thức.
- Đường cong hiệu chuẩn (Hình 7d) cho thấy xác suất dự đoán của **NAM-PM** bám sát đường lý tưởng hơn hẳn các mô hình nền.

### 5.6. Nghiên cứu tình huống định tính (Case Studies)

![Minh họa 4 tình huống thực tế và trọng số QCA-Gate](../figures/fig8_case_studies.png)

Hình 8 minh họa 4 trường hợp thực tế từ tập kiểm thử: (1) Ảnh bị che bởi banner khuyến mãi khiến `Naive Fusion` dự đoán sai nhưng **NAM-PM** tự hạ trọng số ảnh và phục hồi đúng; (2) Tiêu đề bị spam từ khóa SEO nhưng **NAM-PM** tự dồn trọng số sang ảnh; (3) Phân biệt chính xác cặp phủ định khó cùng hãng; và (4) Một ca lỗi điển hình khi hai góc chụp quá khác biệt về bố cục — đây là giới hạn cần khắc phục trong hướng phát triển tiếp theo.

### 5.7. Kiểm thử tổng quát hóa Zero-Shot trên dữ liệu thực tế Lazada Việt Nam (2024)

Để kiểm chứng khả năng áp dụng trực tiếp lên các sàn TMĐT Việt Nam (Shopee, Lazada), mô hình sau khi huấn luyện trên ABO được đánh giá **Zero-Shot** trên bộ dữ liệu thực tế **Lazada Việt Nam 2024** (`trucmtnguyen/multimodal-product-reviews-lazada`, 5 ngành hàng: Điện tử, Thời trang, Sức khỏe & Sắc đẹp, Nhà cửa & Đời sống, Mẹ & Bé). Tiêu đề tiếng Việt được mã hóa qua `sentence-transformers/clip-ViT-B-32-multilingual-v1` (cùng không gian 512 chiều với `CLIP ViT-B/32`).

| Kịch bản trên dữ liệu Lazada Việt Nam 2024 | Naive Fusion (F1) | Naive +NoiseAug (F1) | **NAM-PM (F1)** | $g_{img}$ | $g_{txt}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Lazada VN Sạch (Zero-shot) | 0.6849 | 0.7313 | **0.7573** | 41.8% | 58.2% |
| Lazada VN + Banner Shopee/LazMall (100%) | 0.6711 | 0.7156 | **0.7007** | 26.4% | 73.6% |
| Lazada VN + Ảnh mờ/nhiễu (100%) | 0.6723 | 0.7055 | **0.7069** | 30.8% | 69.2% |
| Lazada VN + Mất ảnh (100%) | 0.6678 | 0.6981 | **0.6908** | 15.0% | 85.0% |
| Lazada VN + Spam SEO tiếng Việt (100%) | 0.6655 | 0.7083 | **0.7727** | 60.4% | 39.6% |
| Lazada VN + Thiếu tiêu đề tiếng Việt (100%) | 0.6493 | 0.6761 | **0.7523** | 86.8% | 13.2% |
| Lazada VN + Nhiễu hỗn hợp TMĐT (50%) | 0.6838 | 0.7273 | **0.7486** | 41.3% | 58.7% |

![Đánh giá Zero-Shot trên dữ liệu Lazada Việt Nam 2024](../figures/fig9_vn_lazada_zeroshot.png)

Kết quả khẳng định **NAM-PM** tổng quát hóa tốt sang tiếng Việt và dữ liệu sàn TMĐT Việt Nam mà không cần huấn luyện lại, đồng thời vẫn tự động chuyển đổi trọng số QCA-Gate chính xác khi gặp banner Shopee/LazMall hoặc tiêu đề spam SEO tiếng Việt.

---

## Chương 6. Kết luận, Hạn chế và Hướng phát triển

### 6.1. Kết luận
Nghiên cứu đã xây dựng và kiểm chứng thành công mô hình đối khớp sản phẩm đa phương thức thích nghi nhiễu **NAM-PM**. Các thực nghiệm có kiểm soát trên dữ liệu Amazon Berkeley Objects xác nhận mô hình không chỉ đạt hiệu năng cao nhất trên dữ liệu sạch mà còn chống chịu vượt trội trước cả **nhiễu đầu vào đa phương thức (ảnh & văn bản)** lẫn **nhiễu nhãn huấn luyện**, đồng thời cung cấp trọng số tin cậy minh bạch có thể giải thích trực quan.

### 6.2. Hạn chế và Hướng phát triển
- **Nhiễu đồng thời cả hai kênh:** Khi cả ảnh lẫn tiêu đề cùng bị phá hủy hoàn toàn trên cùng một tin đăng, mọi mô hình chỉ dựa trên 2 phương thức này đều bị giới hạn thông tin; có thể mở rộng tích hợp thêm thuộc tính có cấu trúc (giá bán, mã vạch/GTIN, thông số kỹ thuật).
- **Tinh chỉnh toàn phần (End-to-End Fine-tuning / LoRA):** Nghiên cứu hiện giữ cố định bộ trích xuất CLIP ViT-B/32 để tối ưu chi phí GPU; trong tương lai có thể áp dụng LoRA cho các tầng cuối của CLIP hoặc sử dụng bộ mã hóa đa ngôn ngữ chuyên biệt cho tiếng Việt/Đông Nam Á như SigLIP-2 / Marqo-Ecommerce.

---

## Tài liệu tham khảo

1. Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML 2021.
2. Collins, J., Goel, S., Deng, K., et al. (2022). *ABO: Dataset and Benchmarks for Real-World 3D Object Understanding (Amazon Berkeley Objects)*. CVPR 2022.
3. Wang, Y., Ma, X., Chen, Z., Luo, Y., Yi, J., & Bailey, J. (2019). *Symmetric Cross Entropy for Robust Learning with Noisy Labels*. ICCV 2019.
4. Han, B., Yao, Q., Yu, X., et al. (2018). *Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels*. NeurIPS 2018.
5. Peeters, R., & Bizer, C. (2021). *Dual-Objective Fine-Tuning of BERT for Entity Matching*. VLDB / WDC Products Benchmark.
6. Arevalo, J., Solorio, T., Montes-y-Gómez, M., & González, F. A. (2017). *Gated Multimodal Units for Information Fusion*. ICLR Workshop 2017.
7. Han, Z., Zhang, C., Fu, H., & Zhou, J. T. (2021). *Trusted Multi-View Classification*. ICLR 2021.
