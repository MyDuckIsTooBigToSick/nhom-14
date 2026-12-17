"""Interactive Gradio Hub for Group 14 — NAM-PM (Shopee / Lazada Product Matching).

Includes 3 tabs:
  1. Test Đối khớp Sản phẩm (Live Shopee/Lazada Vietnamese & English demo + noise simulator)
  2. Xem Kết quả, Biểu đồ & Tải Báo cáo (9 figures + direct download of Bao_cao_Nhom14.docx/.md)
  3. Góp ý Thành viên Nhóm 14 (Persistent feedback log saved to results/team_feedback.json)

Launches locally on http://127.0.0.1:7860 AND creates a public https://*.gradio.live link
so teammates can test, review figures, download the report, and leave comments from any device.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from src.config import CHECKPOINT_DIR, CLIP_MODEL_NAME, DATA_DIR, EMBED_DIM, FIGURES_DIR, REPORT_DIR, RESULTS_DIR
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NaiveMultimodalMatcher
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
)

MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
FEEDBACK_FILE = RESULTS_DIR / "team_feedback.json"

TEAM_MEMBERS = [
    "Lê Thanh An (DTC235200003)",
    "Dương Công Lực (DTC235200479)",
    "Lê Mạnh Thắng (DTC235200866)",
    "Nguyễn Tuấn Vũ (DTC235200996)",
]


def _load_feedback() -> list[dict]:
    if not FEEDBACK_FILE.exists():
        return []
    try:
        return json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _format_feedback_md(items: list[dict]) -> str:
    if not items:
        return "_Chưa có góp ý nào. Các thành viên có thể gửi nhận xét hoặc yêu cầu bổ sung ở form bên trái._"
    lines = ["### Danh sách góp ý của Nhóm 14\n"]
    for idx, it in enumerate(reversed(items), 1):
        lines.append(
            f"**#{len(items) - idx + 1} — {it['member']}** · `{it['section']}` · _{it['timestamp']}_\n"
            f"> {it['comment']}\n"
        )
    return "\n".join(lines)


def _submit_feedback(member: str, section: str, comment: str):
    text = (comment or "").strip()
    items = _load_feedback()
    if not text:
        return _format_feedback_md(items), "", "Vui lòng nhập nội dung góp ý trước khi gửi."
    items.append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "member": member,
            "section": section,
            "comment": text,
        }
    )
    FEEDBACK_FILE.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return _format_feedback_md(items), "", f"Đã lưu góp ý của {member} thành công!"


def load_demo_engine():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=device)
    try:
        multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=device, local_files_only=True)
        print(f"[Demo] Loaded local Multilingual Vietnamese text encoder: {MULTILINGUAL_TEXT_MODEL}")
    except Exception:
        multi_txt = None
        print("[Demo] Multilingual text model not yet in local cache; using CLIP built-in text encoder for instant startup.")

    scalers = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
    img_mean, img_scale = scalers["img_mean"], scalers["img_scale"]
    txt_mean, txt_scale = scalers["txt_mean"], scalers["txt_scale"]

    naive_ckpt = torch.load(CHECKPOINT_DIR / "M4_Naive_Fusion.pt", map_location=device, weights_only=False)
    naive_model = NaiveMultimodalMatcher(EMBED_DIM, 384).to(device)
    naive_model.load_state_dict(naive_ckpt["state_dict"])
    naive_model.eval()

    nampm_ckpt = torch.load(CHECKPOINT_DIR / "M7_NAM_PM_Full.pt", map_location=device, weights_only=False)
    nampm_model = NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True).to(device)
    nampm_model.load_state_dict(nampm_ckpt["state_dict"])
    nampm_model.eval()

    return (
        device,
        extractor,
        multi_txt,
        (img_mean, img_scale, txt_mean, txt_scale),
        (naive_model, float(naive_ckpt["threshold"])),
        (nampm_model, float(nampm_ckpt["threshold"])),
    )


def _load_vn_examples():
    p = DATA_DIR / "vn_lazada" / "vn_lazada_pairs.parquet"
    if not p.exists():
        return []
    df = pd.read_parquet(p)
    pos = df[df["label"] == 1].head(3)
    neg = df[df["label"] == 0].head(2)
    ex = []
    for _, r in pd.concat([pos, neg]).iterrows():
        if Path(r["left_img"]).exists() and Path(r["right_img"]).exists():
            ex.append([r["left_img"], r["left_text"], r["right_img"], r["right_text"], "banner", "clean"])
    return ex


def _load_figure_gallery():
    captions = [
        ("fig1_eda_dataset.png", "Hình 1: Phân bố tập dữ liệu & ngành hàng ABO"),
        ("fig2_noise_examples.png", "Hình 2: Minh họa các dạng nhiễu ảnh TMĐT"),
        ("fig3_clean_benchmark.png", "Hình 3: So sánh 8 mô hình trên tập sạch (95% CI)"),
        ("fig4_input_noise_curves.png", "Hình 4: Suy giảm F1 khi nhiễu đầu vào 0% → 50%"),
        ("fig5_adaptive_gate_behavior.png", "Hình 5: Hiệu năng theo dạng nhiễu & trọng số QCA-Gate"),
        ("fig6_label_noise_robustness.png", "Hình 6: Chống chịu nhiễu nhãn huấn luyện 0% → 30%"),
        ("fig7_error_analysis_confusion_calibration.png", "Hình 7: Ma trận nhầm lẫn, phân tích độ khó & hiệu chuẩn"),
        ("fig8_case_studies.png", "Hình 8: 4 tình huống đối khớp thực tế (Case Studies)"),
        ("fig9_vn_lazada_zeroshot.png", "Hình 9: Đánh giá Zero-Shot trên Lazada Việt Nam 2024"),
    ]
    out = []
    for fname, cap in captions:
        fp = FIGURES_DIR / fname
        if fp.exists():
            out.append((str(fp), cap))
    return out


def build_interface():
    device, extractor, multi_txt, scaler_stats, (naive_model, naive_th), (nampm_model, nampm_th) = load_demo_engine()
    img_mean, img_scale, txt_mean, txt_scale = scaler_stats

    @torch.inference_mode()
    def predict(img_a, title_a, img_b, title_b, img_b_noise, txt_b_noise):
        if img_a is None or img_b is None:
            return None, "Vui lòng tải đủ 2 ảnh sản phẩm (từ Shopee / Lazada / máy tính).", {}
        rng = random.Random(42)
        im_a = Image.fromarray(img_a).convert("RGB") if isinstance(img_a, np.ndarray) else img_a.convert("RGB")
        im_b = Image.fromarray(img_b).convert("RGB") if isinstance(img_b, np.ndarray) else img_b.convert("RGB")

        t_a = (title_a or "").strip()
        t_b = (title_b or "").strip()

        if img_b_noise != "clean":
            im_b, _ = corrupt_image(im_b, rng, mode=img_b_noise, severity=0.85)
        if txt_b_noise == "vn_spam":
            words = t_b.split()
            keep_k = max(2, int(len(words) * 0.45))
            spam = rng.choices(VN_SPAM_KEYWORDS, k=4)
            t_b = " ".join(spam[:2] + words[:keep_k] + spam[2:])
        elif txt_b_noise != "clean":
            t_b, _ = corrupt_text(t_b, rng, mode=txt_b_noise, severity=0.85)

        img_embs = extractor.encode_images([im_a, im_b], batch_size=2)
        if multi_txt is not None:
            txt_embs = multi_txt.encode(
                [t_a if t_a else " ", t_b if t_b else " "],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
        else:
            txt_embs = extractor.encode_texts([t_a if t_a else " ", t_b if t_b else " "], batch_size=2)

        q_i1 = (compute_image_quality_cues(im_a) - img_mean) / img_scale
        q_i2 = (compute_image_quality_cues(im_b) - img_mean) / img_scale
        q_t1 = (compute_text_quality_cues(t_a) - txt_mean) / txt_scale
        q_t2 = (compute_text_quality_cues(t_b) - txt_mean) / txt_scale

        def _t(arr):
            return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).to(device)

        out_naive = naive_model(_t(img_embs[0]), _t(img_embs[1]), _t(txt_embs[0]), _t(txt_embs[1]))
        out_nampm = nampm_model(
            _t(img_embs[0]),
            _t(img_embs[1]),
            _t(txt_embs[0]),
            _t(txt_embs[1]),
            _t(q_i1),
            _t(q_i2),
            _t(q_t1),
            _t(q_t2),
        )

        p_naive = float(torch.sigmoid(out_naive["logit"]).item())
        p_nampm = float(torch.sigmoid(out_nampm["logit"]).item())
        g_img = float(out_nampm["g_img"].item())
        g_txt = float(out_nampm["g_txt"].item())

        verdict_naive = "KHỚP (Cùng sản phẩm)" if p_naive >= naive_th else "KHÔNG KHỚP"
        verdict_nampm = "KHỚP (Cùng sản phẩm)" if p_nampm >= nampm_th else "KHÔNG KHỚP"

        report_md = (
            f"### Kết quả đối khớp sản phẩm (Hỗ trợ tiếng Việt Shopee / Lazada)\n"
            f"- **Tiêu đề B sau mô phỏng nhiễu:** `{t_b if t_b else '(trống)'}`\n\n"
            f"| Mô hình | Xác suất khớp | Ngưỡng | Kết luận |\n"
            f"| :--- | :---: | :---: | :--- |\n"
            f"| **Naive Fusion (Baseline)** | `{p_naive*100:.1f}%` | `{naive_th:.2f}` | {verdict_naive} |\n"
            f"| **NAM-PM (Đề xuất)** | **`{p_nampm*100:.1f}%`** | `{nampm_th:.2f}` | **{verdict_nampm}** |\n"
        )
        gate_dict = {"Trọng số nhánh Ảnh (g_img)": g_img, "Trọng số nhánh Văn bản (g_txt)": g_txt}
        return im_b, report_md, gate_dict

    examples = _load_vn_examples()
    gallery_items = _load_figure_gallery()
    docx_path = str(REPORT_DIR / "Bao_cao_Nhom14.docx") if (REPORT_DIR / "Bao_cao_Nhom14.docx").exists() else None
    md_path = str(REPORT_DIR / "Bao_cao_Nhom14.md") if (REPORT_DIR / "Bao_cao_Nhom14.md").exists() else None
    report_files = [p for p in [docx_path, md_path] if p is not None]

    with gr.Blocks(title="NAM-PM — Nhóm 14 | Đối khớp sản phẩm Shopee / Lazada") as demo:
        gr.Markdown(
            "# Nghiên cứu Mô hình Đối khớp Sản phẩm Đa phương thức Thích nghi Nhiễu (NAM-PM)\n"
            "**Nhóm 14 — Môn Học máy:** Lê Thanh An · Dương Công Lực · Lê Mạnh Thắng · Nguyễn Tuấn Vũ"
        )

        with gr.Tabs():
            with gr.Tab("1. Test trực tiếp Shopee / Lazada"):
                gr.Markdown(
                    "Tải lên 2 ảnh + dán tiêu đề tiếng Việt từ **Shopee / Lazada** (hoặc bấm chọn mẫu Lazada Việt Nam bên dưới) "
                    "để so sánh trực tiếp **Naive Fusion** vs **NAM-PM (Đề xuất)**."
                )
                with gr.Row():
                    with gr.Column():
                        in_img_a = gr.Image(label="Ảnh sản phẩm A (Shopee / Lazada)", type="pil")
                        in_txt_a = gr.Textbox(
                            label="Tiêu đề sản phẩm A (Tiếng Việt / Tiếng Anh)",
                            placeholder="VD: Tai nghe Bluetooth AirPods Pro 2 chính hãng...",
                        )
                    with gr.Column():
                        in_img_b = gr.Image(label="Ảnh sản phẩm B (Shopee / Lazada)", type="pil")
                        in_txt_b = gr.Textbox(
                            label="Tiêu đề sản phẩm B (Tiếng Việt / Tiếng Anh)",
                            placeholder="VD: AirPod Pro Gen 2 chống ồn chủ động...",
                        )

                with gr.Row():
                    in_img_noise = gr.Dropdown(
                        choices=[
                            ("Sạch (Không nhiễu)", "clean"),
                            ("Banner khuyến mãi Shopee/LazMall", "banner"),
                            ("Làm mờ + Nhiễu ảnh", "blur"),
                            ("Che khuất ngẫu nhiên", "occlusion"),
                            ("Mất/Lỗi ảnh (Missing)", "missing"),
                        ],
                        value="clean",
                        label="Mô phỏng nhiễu Ảnh B",
                    )
                    in_txt_noise = gr.Dropdown(
                        choices=[
                            ("Sạch (Không nhiễu)", "clean"),
                            ("Spam từ khóa SEO tiếng Việt", "vn_spam"),
                            ("Mất từ ngẫu nhiên", "drop"),
                            ("Lỗi chính tả", "typo"),
                            ("Thiếu tiêu đề (Missing)", "missing"),
                        ],
                        value="clean",
                        label="Mô phỏng nhiễu Tiêu đề B",
                    )

                btn = gr.Button("Chạy đối khớp sản phẩm", variant="primary")
                with gr.Row():
                    out_img_b = gr.Image(label="Ảnh B thực tế đưa vào mô hình")
                    out_md = gr.Markdown(label="Kết quả so sánh")
                    out_gate = gr.Label(label="Trọng số thích nghi QCA-Gate (NAM-PM)")

                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[in_img_a, in_txt_a, in_img_b, in_txt_b, in_img_noise, in_txt_noise],
                        label="Mẫu sản phẩm thực tế từ Lazada Việt Nam 2024 (Bấm để thử ngay)",
                    )

                btn.click(
                    predict,
                    inputs=[in_img_a, in_txt_a, in_img_b, in_txt_b, in_img_noise, in_txt_noise],
                    outputs=[out_img_b, out_md, out_gate],
                )

            with gr.Tab("2. Xem Kết quả, Biểu đồ & Tải Báo cáo"):
                gr.Markdown(
                    "### Tải trực tiếp file Báo cáo hoàn chỉnh của Nhóm 14\n"
                    "Các thành viên có thể tải file Word (`.docx`) về xem và chỉnh sửa, đồng thời kiểm tra toàn bộ 9 biểu đồ thực nghiệm bên dưới."
                )
                if report_files:
                    gr.File(value=report_files, label="Tài liệu báo cáo (Word .docx & Markdown .md)")
                gr.Gallery(
                    value=gallery_items,
                    label="Toàn bộ 9 biểu đồ thực nghiệm (300 DPI)",
                    columns=2,
                    height="auto",
                    object_fit="contain",
                )

            with gr.Tab("3. Góp ý & Bổ sung của Thành viên Nhóm 14"):
                gr.Markdown(
                    "### Khu vực nhận góp ý từ các thành viên\n"
                    "Thành viên nào muốn bổ sung nội dung báo cáo, chỉnh biểu đồ, thêm thí nghiệm hoặc góp ý slide hãy gửi ngay tại đây — "
                    "mọi góp ý được lưu tự động vào `results/team_feedback.json`."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        fb_member = gr.Dropdown(choices=TEAM_MEMBERS, value=TEAM_MEMBERS[0], label="Thành viên góp ý")
                        fb_section = gr.Dropdown(
                            choices=[
                                "Báo cáo Word (Chương 1–6)",
                                "Mô hình & Mã nguồn (NAM-PM)",
                                "Thí nghiệm Shopee / Lazada VN",
                                "Biểu đồ & Case Study",
                                "Slide thuyết trình & Demo",
                                "Ý kiến khác",
                            ],
                            value="Báo cáo Word (Chương 1–6)",
                            label="Hạng mục muốn bổ sung / sửa",
                        )
                        fb_comment = gr.Textbox(
                            lines=4,
                            label="Nội dung góp ý / Yêu cầu bổ sung",
                            placeholder="VD: Bổ sung thêm phần so sánh tốc độ suy luận, hoặc thêm 2 cặp sản phẩm Shopee vào slide...",
                        )
                        fb_btn = gr.Button("Gửi góp ý", variant="primary")
                        fb_status = gr.Markdown("")
                    with gr.Column(scale=1):
                        fb_list = gr.Markdown(_format_feedback_md(_load_feedback()))

                fb_btn.click(
                    _submit_feedback,
                    inputs=[fb_member, fb_section, fb_comment],
                    outputs=[fb_list, fb_comment, fb_status],
                )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        allowed_paths=[str(DATA_DIR), str(FIGURES_DIR), str(REPORT_DIR)],
    )
