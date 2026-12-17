"""Build a clean, visual-first, minimal-text 17-slide ICTU PowerPoint presentation
strictly built on `report_latex/Phông pp-ictu.pptx` (using its exact master,
safe margins, official theme palette, and Arial typography), plus the synced
speaking script and defense Q&A document (Markdown + Word .docx).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor as DocRGB
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt as PptPt

from src.config import FIGURES_DIR, ROOT_DIR

PRES_DIR = ROOT_DIR / "presentation"
PRES_DIR.mkdir(parents=True, exist_ok=True)
ICTU_TEMPLATE = ROOT_DIR / "report_latex" / "Phông pp-ictu.pptx"

# Official theme palette extracted directly from `Phông pp-ictu.pptx` (theme1.xml + image8.png)
ICTU_BLUE = RGBColor(6, 61, 121)      # #063D79 (accent1)
ICTU_MID = RGBColor(10, 78, 154)      # #0A4E9A
ICTU_LIGHT = RGBColor(235, 242, 250)  # Soft tint of ICTU_BLUE
ICTU_GREEN = RGBColor(0, 132, 57)     # #008439 (accent3)
GREEN_TINT = RGBColor(232, 246, 238)
ICTU_RED = RGBColor(185, 39, 0)       # #B92700 (accent2)
RED_TINT = RGBColor(253, 240, 236)
ICTU_GOLD = RGBColor(185, 112, 0)     # #B97000 (accent4)
GOLD_TINT = RGBColor(255, 246, 232)
GREY_LINE = RGBColor(216, 218, 220)   # #D8DADC (accent5)
DARK = RGBColor(34, 38, 44)
MUTED = RGBColor(96, 104, 116)
WHITE = RGBColor(255, 255, 255)
CARD_BG = RGBColor(248, 250, 252)

FONT_MAIN = "Arial"


def _clear_existing_slides(prs: Presentation) -> None:
    xml_slides = prs.slides._sldIdLst
    for sldId in list(xml_slides):
        rId = sldId.rId
        prs.part.drop_rel(rId)
        xml_slides.remove(sldId)


def _set_notes(slide, text: str) -> None:
    tf = slide.notes_slide.notes_text_frame
    tf.text = text.strip()


def _add_slide(prs: Presentation, title: str, notes: str = ""):
    """Add a content slide using official ICTU Layout 4 ('Nur Titel'),
    preserving the exact header bar, divider line (y=0.57), and bottom ICTU banner (y=5.02).
    """
    slide = prs.slides.add_slide(prs.slide_layouts[4])
    sh = slide.shapes.title
    if sh is not None:
        sh.text = title
        sh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in sh.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT
            for r in p.runs:
                r.font.name = FONT_MAIN
                r.font.size = PptPt(17.5)
                r.font.bold = True
                r.font.color.rgb = ICTU_BLUE
    if notes:
        _set_notes(slide, notes)
    return slide


def _add_rect(slide, left: float, top: float, w: float, h: float, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 0.75, rounded: bool = True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(w), Inches(h))
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = PptPt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def _add_accent_card(
    slide,
    left: float,
    top: float,
    w: float,
    h: float,
    title: str,
    bullets: List[str],
    accent: RGBColor = ICTU_BLUE,
    fill: RGBColor = CARD_BG,
    title_sz: float = 13.5,
    body_sz: float = 12.0,
):
    """Modern airy card with thin left accent stripe and minimal bullet text."""
    _add_rect(slide, left, top, w, h, fill=fill, line=GREY_LINE, line_pt=0.75, rounded=False)
    _add_rect(slide, left, top, 0.07, h, fill=accent, line=None, rounded=False)

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.10), Inches(w - 0.24), Inches(h - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.space_after = PptPt(10 if h >= 2.0 else 5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_MAIN
    r0.font.size = PptPt(title_sz)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for line in bullets:
        p = tf.add_paragraph()
        p.space_after = PptPt(12 if h >= 2.0 else 4)
        r = p.add_run()
        r.text = f"•  {line}"
        r.font.name = FONT_MAIN
        r.font.size = PptPt(body_sz)
        r.font.color.rgb = DARK


def _add_kpi(
    slide,
    left: float,
    top: float,
    w: float,
    h: float,
    value: str,
    label: str,
    accent: RGBColor = ICTU_GREEN,
    fill: RGBColor = GREEN_TINT,
    val_sz: float = 22.0,
    lbl_sz: float = 10.5,
):
    """High-impact KPI stat card with large number and concise 3-6 word caption."""
    _add_rect(slide, left, top, w, h, fill=fill, line=accent, line_pt=1.2, rounded=True)
    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.04), Inches(w - 0.16), Inches(h - 0.08))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    r0 = p0.add_run()
    r0.text = value
    r0.font.name = FONT_MAIN
    r0.font.size = PptPt(val_sz)
    r0.font.bold = True
    r0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.space_before = PptPt(2)
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_MAIN
    r1.font.size = PptPt(lbl_sz)
    r1.font.color.rgb = DARK


def _add_pill(
    slide,
    left: float,
    top: float,
    w: float,
    h: float,
    text: str,
    fill: RGBColor = ICTU_BLUE,
    fg: RGBColor = WHITE,
    font_sz: float = 11.0,
    bold: bool = True,
):
    sh = _add_rect(slide, left, top, w, h, fill=fill, line=None, rounded=True)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = PptPt(font_sz)
    r.font.bold = bold
    r.font.color.rgb = fg
    return sh


def _add_pillar(
    slide,
    left: float,
    top: float,
    w: float,
    h: float,
    num: str,
    title: str,
    points: List[str],
    formula: str,
    accent: RGBColor,
    tint: RGBColor,
):
    """Clean vertical column card: colored header bar + 3 crisp bullets + formula pill."""
    _add_rect(slide, left, top, w, h, fill=WHITE, line=GREY_LINE, line_pt=0.9, rounded=False)
    # Header strip
    _add_rect(slide, left, top, w, 0.56, fill=accent, line=None, rounded=False)
    tb_h = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.04), Inches(w - 0.24), Inches(0.48))
    tf_h = tb_h.text_frame
    tf_h.word_wrap = True
    tf_h.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf_h.paragraphs[0]
    r = p.add_run()
    r.text = f"{num}  {title}"
    r.font.name = FONT_MAIN
    r.font.size = PptPt(12.5)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Bullets
    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.80), Inches(w - 0.32), Inches(h - 1.56))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, pt in enumerate(points):
        pp = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        pp.space_after = PptPt(15)
        rr = pp.add_run()
        rr.text = f"•  {pt}"
        rr.font.name = FONT_MAIN
        rr.font.size = PptPt(12.2)
        rr.font.color.rgb = DARK

    # Formula pill at bottom
    _add_pill(slide, left + 0.14, top + h - 0.58, w - 0.28, 0.44, formula, fill=tint, fg=accent, font_sz=10.5, bold=True)


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, border: RGBColor | None = None):
    if not img_path.exists():
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    if border is not None:
        _add_rect(slide, x - 0.04, y - 0.04, w + 0.08, h + 0.08, fill=WHITE, line=border, line_pt=1.2, rounded=False)
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(
    slide,
    left: float,
    top: float,
    w: float,
    h: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float] | None = None,
    font_sz: float = 11.0,
    highlight_rows: set[int] | None = None,
):
    tbl_shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(w), Inches(h))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_idx, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ICTU_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_MAIN
        r.font.size = PptPt(font_sz)
        r.font.bold = True
        r.font.color.rgb = WHITE

    hl_set = highlight_rows or set()
    for r_idx, row in enumerate(rows):
        is_hl = r_idx in hl_set
        bg = GREEN_TINT if is_hl else (ICTU_LIGHT if r_idx % 2 == 1 else WHITE)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            sval = str(val)
            r.text = sval
            r.font.name = FONT_MAIN
            r.font.size = PptPt(font_sz - 0.5)
            is_pos = ("100%" in sval) or (sval.startswith("+") and "%" in sval)
            r.font.bold = is_hl or is_pos or c_idx == 0
            r.font.color.rgb = ICTU_GREEN if (is_hl or is_pos) else (ICTU_BLUE if c_idx == 0 else DARK)


def _add_arrow_right(slide, left: float, top: float, w: float = 0.24, h: float = 0.26, color: RGBColor = ICTU_MID):
    sh = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()


def build_pptx() -> Path:
    prs = Presentation(str(ICTU_TEMPLATE))
    _clear_existing_slides(prs)

    # ==================================================================
    # SLIDE 1: Official ICTU Cover (Layout 0 — Titelfolie)
    # Safe zone strictly below ICTU header (y >= 1.55) and above footer (y <= 5.10)
    # ==================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[0])
    ph_title = s1.placeholders[0]
    ph_title.left = Inches(0.50)
    ph_title.top = Inches(1.62)
    ph_title.width = Inches(9.00)
    ph_title.height = Inches(1.30)
    ph_title.text = (
        "NGHIÊN CỨU MÔ HÌNH ĐỐI KHỚP SẢN PHẨM ĐA PHƯƠNG THỨC\n"
        "THÍCH NGHI VỚI NHIỄU DỮ LIỆU TRONG THƯƠNG MẠI ĐIỆN TỬ"
    )
    ph_title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for p in ph_title.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        p.space_after = PptPt(4)
        for r in p.runs:
            r.font.name = FONT_MAIN
            r.font.size = PptPt(19.5)
            r.font.bold = True
            r.font.color.rgb = ICTU_BLUE

    # Accent line separating title and metadata
    _add_rect(s1, 3.80, 3.04, 2.40, 0.05, fill=ICTU_GREEN, line=None, rounded=False)

    ph_sub = s1.placeholders[1]
    ph_sub.left = Inches(0.80)
    ph_sub.top = Inches(3.22)
    ph_sub.width = Inches(8.40)
    ph_sub.height = Inches(1.75)
    ph_sub.text = (
        "Kiến trúc đề xuất: NAM-PM  (Noise-Adaptive Multimodal Product Matching)\n"
        "Học phần: Học máy   |   GVHD: TS. Trần Quang Quý   |   ICTU 2026\n\n"
        "Nhóm 14:  Lê Thanh An · Dương Công Lực · Lê Mạnh Thắng · Nguyễn Tuấn Vũ"
    )
    for idx, p in enumerate(ph_sub.text_frame.paragraphs):
        p.alignment = PP_ALIGN.CENTER
        p.space_after = PptPt(4)
        for r in p.runs:
            r.font.name = FONT_MAIN
            r.font.size = PptPt(13.0 if idx == 0 else (11.5 if idx == 1 else 12.0))
            r.font.bold = idx in (0, 3)
            r.font.color.rgb = ICTU_GREEN if idx == 0 else (ICTU_BLUE if idx == 3 else DARK)

    _set_notes(
        s1,
        "[Người trình bày: Lê Thanh An — 45 giây]\n"
        "Em xin kính chào thầy TS. Trần Quang Quý và các bạn. Đại diện Nhóm 14 (Lê Thanh An – DTC235200003, "
        "Dương Công Lực – DTC235200479, Lê Mạnh Thắng – DTC235200866, Nguyễn Tuấn Vũ – DTC235200996), "
        "chúng em xin trình bày đề tài Học máy: 'Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi "
        "với nhiễu dữ liệu trong thương mại điện tử' với kiến trúc đề xuất NAM-PM.",
    )

    # ==================================================================
    # SLIDE 2: Đặt vấn đề & Mục tiêu (Visual Contrast + 4-Step Strip)
    # ==================================================================
    s2 = _add_slide(
        prs,
        "1. Đặt vấn đề & Mục tiêu nghiên cứu",
        "[Lê Thanh An — 1 phút]\n"
        "Trên Shopee, Lazada, Amazon, cùng một sản phẩm vật lý được hàng chục shop đăng tải với hình ảnh và tiêu đề khác nhau. "
        "Bài toán đối khớp sản phẩm cần xác định 2 tin đăng có trỏ tới cùng một sản phẩm không — ngay cả khi dữ liệu chứa nhiều nhiễu. "
        "Các mô hình truyền thống (đơn phương thức hay ghép nối tĩnh Naive Fusion) giữ trọng số cố định nên chỉ cần 1 kênh bị nhiễu là kéo sai toàn bộ, "
        "còn hàm BCE dễ học thuộc nhãn sai. Nhóm đề xuất NAM-PM với 4 mục tiêu xuyên suốt từ dữ liệu sạch đến Web Demo tiếng Việt.",
    )
    _add_accent_card(
        s2, 0.45, 0.80, 4.40, 2.28,
        "Hạn chế mô hình truyền thống",
        [
            "Đơn phương thức: gãy khi mất 1 kênh",
            "Ghép nối tĩnh: 1 kênh nhiễu kéo sai cả cặp",
            "Hàm BCE chuẩn: dễ ghi nhớ 10–30% nhãn sai",
        ],
        accent=ICTU_RED, fill=RED_TINT, title_sz=14.0, body_sz=12.5,
    )
    _add_accent_card(
        s2, 5.15, 0.80, 4.40, 2.28,
        "Đề xuất của Nhóm 14 (NAM-PM)",
        [
            "12 tín hiệu chất lượng không cần nhãn",
            "QCA-Gate tự điều chỉnh trọng số Ảnh ↔ Chữ",
            "NAM-Loss chống nhiễu nhãn + Demo VN",
        ],
        accent=ICTU_GREEN, fill=GREEN_TINT, title_sz=14.0, body_sz=12.5,
    )

    # Bottom 4-step milestone flow
    steps_s2 = [
        ("01  Dữ liệu sạch", "25.860 cặp ABO\n400 cặp Lazada VN", ICTU_BLUE),
        ("02  Mô hình NAM-PM", "QCA-Gate · Bridge\nNAM-Loss (SCE)", ICTU_MID),
        ("03  Thực nghiệm", "8 mô hình · 95% CI\nNhiễu 0% → 50%", ICTU_GOLD),
        ("04  Sản phẩm Demo", "Web Gradio tiếng Việt\nShopee / Lazada", ICTU_GREEN),
    ]
    x_pos = 0.45
    for idx, (st_t, st_b, col) in enumerate(steps_s2):
        _add_rect(s2, x_pos, 3.42, 2.08, 1.32, fill=WHITE, line=col, line_pt=1.3, rounded=True)
        _add_pill(s2, x_pos + 0.08, 3.50, 1.92, 0.34, st_t, fill=col, fg=WHITE, font_sz=10.5)
        tb = s2.shapes.add_textbox(Inches(x_pos + 0.08), Inches(3.92), Inches(1.92), Inches(0.76))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for j, ln in enumerate(st_b.split("\n")):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = ln
            r.font.name = FONT_MAIN
            r.font.size = PptPt(10.5)
            r.font.color.rgb = DARK
        if idx < 3:
            _add_arrow_right(s2, x_pos + 2.13, 3.96, 0.22, 0.24, color=ICTU_MID)
        x_pos += 2.34

    # ==================================================================
    # SLIDE 3: 4 Dạng nhiễu dữ liệu trong TMĐT (Hero Visual + 4 Mini Tags)
    # ==================================================================
    s3 = _add_slide(
        prs,
        "2. Bốn dạng nhiễu dữ liệu thực tế trong TMĐT",
        "[Dương Công Lực — 1 phút]\n"
        "Khác với cách cộng nhiễu Gaussian giả lập lên vector, nhóm tác động trực tiếp lên ảnh pixel RGB gốc và chuỗi tiêu đề gốc "
        "(làm mờ, dán khung khuyến mãi Shopee/LazMall, che khuất, xóa trắng ảnh; spam từ khóa SEO, mất từ, sai chính tả). "
        "Các chỉ số không nhãn như độ nét Sharp, độ bão hòa viền BorderSat và cờ ảnh phẳng Flat thay đổi rất rõ giữa các trạng thái.",
    )
    _add_picture_fit(s3, FIGURES_DIR / "fig2_noise_examples.png", 0.38, 0.68, 9.24, 2.75)

    noise_tags = [
        ("1. Nhiễu Hình ảnh", "Banner KM · Mờ\nChe khuất · Mất ảnh", ICTU_GOLD, GOLD_TINT),
        ("2. Nhiễu Văn bản", "Spam SEO · Mất từ\nChính tả · Thiếu chữ", ICTU_BLUE, ICTU_LIGHT),
        ("3. Lệch pha chéo", "Đứt gãy ngữ nghĩa\nẢnh ↔ Tiêu đề", ICTU_GREEN, GREEN_TINT),
        ("4. Nhiễu Nhãn", "10%–30% cặp Train\nbị gán sai nhãn", ICTU_RED, RED_TINT),
    ]
    for i, (nt, nb, acc, tint) in enumerate(noise_tags):
        lx = 0.45 + i * 2.32
        _add_rect(s3, lx, 3.58, 2.15, 1.24, fill=tint, line=acc, line_pt=1.1, rounded=True)
        tb = s3.shapes.add_textbox(Inches(lx + 0.10), Inches(3.64), Inches(1.95), Inches(1.12))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.space_after = PptPt(4)
        r0 = p0.add_run()
        r0.text = nt
        r0.font.name = FONT_MAIN
        r0.font.size = PptPt(11.5)
        r0.font.bold = True
        r0.font.color.rgb = acc
        for ln in nb.split("\n"):
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = ln
            r.font.name = FONT_MAIN
            r.font.size = PptPt(10.5)
            r.font.color.rgb = DARK

    # ==================================================================
    # SLIDE 4: Cơ sở lý thuyết nền tảng (3 Clean Vertical Pillars)
    # ==================================================================
    s4 = _add_slide(
        prs,
        "3. Cơ sở lý thuyết nền tảng",
        "[Dương Công Lực — 1 phút]\n"
        "Đề tài kế thừa ba trụ cột khoa học chính: (1) Không gian biểu diễn chung ảnh–ngôn ngữ CLIP ViT-B/32 (Radford et al., ICML 2021) "
        "và mở rộng đa ngôn ngữ tiếng Việt bằng Knowledge Distillation (Reimers & Gurevych, EMNLP 2020); "
        "(2) Hợp nhất có cổng GMU (Arevalo et al., 2020), Trusted Multi-View (Han et al., TPAMI 2023) và ModDrop (Neverova et al., TPAMI 2016); "
        "(3) Học bền vững với nhiễu nhãn qua Symmetric Cross-Entropy (Wang et al., ICCV 2019) và Small-Loss / Early-Learning (Han et al., 2018; Liu et al., 2020).",
    )
    _add_pillar(
        s4, 0.45, 0.78, 2.90, 4.02, "01", "CLIP & Đa ngôn ngữ",
        [
            "Ảnh & chữ chung không gian 512 chiều [12, 20]",
            "Đo nhất quán nội tại (s_IT) & chéo (s_c)",
            "Chưng cất đa ngôn ngữ cho tiếng Việt [18]",
        ],
        "e_I, e_T ∈ R^512 (L2-norm)",
        ICTU_BLUE, ICTU_LIGHT,
    )
    _add_pillar(
        s4, 3.55, 0.78, 2.90, 4.02, "02", "Hợp nhất có cổng",
        [
            "Trọng số động theo từng mẫu (GMU, TMC) [13, 14]",
            "Modality Dropout chống mất phương thức [21]",
            "Cấp tín hiệu chất lượng không cần nhãn",
        ],
        "h = g_img·h_I + g_txt·h_T",
        ICTU_GREEN, GREEN_TINT,
    )
    _add_pillar(
        s4, 6.65, 0.78, 2.90, 4.02, "03", "Chống nhiễu nhãn",
        [
            "BCE dễ ghi nhớ nhãn sai (memorization) [7, 10]",
            "Symmetric Cross-Entropy có cận trên [9]",
            "Hạ trọng số mẫu loss cao sau Warmup [8, 22]",
        ],
        "L_SCE = α·BCE + β·RCE",
        ICTU_GOLD, GOLD_TINT,
    )

    # ==================================================================
    # SLIDE 5: Kiến trúc tổng thể NAM-PM (Full-Canvas Hero Diagram)
    # ==================================================================
    s5 = _add_slide(
        prs,
        "4. Kiến trúc đề xuất: NAM-PM",
        "[Lê Thanh An — 1 phút 15 giây]\n"
        "Đây là sơ đồ kiến trúc tổng thể NAM-PM gồm 4 khối nối tiếp: (1) Trích xuất vector CLIP và 12 tín hiệu chất lượng nội tại không nhãn; "
        "(2) Ba nhánh mã hóa tương tác tách biệt: Ảnh, Văn bản và Cầu nối liên phương thức Cross-Modal Bridge; "
        "(3) Bộ cổng thích nghi QCA-Gate kết hợp phần dư logit; và (4) Huấn luyện chịu nhiễu bằng Modality Dropout + NAM-Loss.",
    )
    _add_picture_fit(s5, FIGURES_DIR / "nampm_architecture.png", 0.35, 0.66, 9.30, 3.74)
    badges_s5 = [
        ("1,13M tham số", ICTU_BLUE, ICTU_LIGHT),
        ("Trễ 0,007 ms / cặp", ICTU_GREEN, GREEN_TINT),
        ("12 tín hiệu không nhãn", ICTU_GOLD, GOLD_TINT),
        ("Giải thích (g_img, g_txt)", ICTU_MID, ICTU_LIGHT),
    ]
    for i, (txt, acc, tint) in enumerate(badges_s5):
        _add_pill(s5, 0.45 + i * 2.32, 4.48, 2.15, 0.38, txt, fill=tint, fg=acc, font_sz=10.5)

    # ==================================================================
    # SLIDE 6: 3 Cơ chế cốt lõi của NAM-PM (Horizontal 3-Step Visual Flow)
    # ==================================================================
    s6 = _add_slide(
        prs,
        "5. Ba cơ chế cốt lõi của NAM-PM",
        "[Lê Thanh An — 1 phút]\n"
        "Ba cơ chế phối hợp tạo nên khả năng thích nghi nhiễu: (1) 12 tín hiệu chất lượng không cần nhãn phát hiện trực tiếp ảnh mờ (Laplacian), "
        "banner viền 18%, ảnh phẳng và tiêu đề spam SEO Anh/Việt; (2) QCA-Gate đọc 34 đặc trưng chẩn đoán để sinh trọng số mềm (g_img, g_txt) "
        "và cổng cầu nối g_cross; (3) Huấn luyện kết hợp 28% ảnh nhiễu + 28% chữ nhiễu mỗi batch cùng hàm lỗi NAM-Loss có Warmup 4 epoch.",
    )
    _add_pillar(
        s6, 0.42, 0.78, 2.86, 4.02, "①", "12 Tín hiệu chất lượng",
        [
            "6 Ảnh: Laplacian mờ, viền 18%, ảnh phẳng [28]",
            "6 Chữ: Spam SEO, độ dài, mã số, từ vựng",
            "Chuẩn hóa riêng tập Train (0% rò rỉ)",
        ],
        "q_I ∈ R^6   |   q_T ∈ R^6",
        ICTU_BLUE, ICTU_LIGHT,
    )
    _add_arrow_right(s6, 3.33, 2.62, 0.22, 0.26, color=ICTU_MID)
    _add_pillar(
        s6, 3.59, 0.78, 2.86, 4.02, "②", "QCA-Gate & Bridge",
        [
            "Chẩn đoán 34 chiều (cosine + chất lượng)",
            "Cổng mềm (g_img, g_txt) + cầu nối chéo",
            "Hợp nhất đặc trưng + phần dư logit",
        ],
        "z = f(h_joint) + λ(g_I z_I + g_T z_T)",
        ICTU_GREEN, GREEN_TINT,
    )
    _add_arrow_right(s6, 6.50, 2.62, 0.22, 0.26, color=ICTU_MID)
    _add_pillar(
        s6, 6.76, 0.78, 2.86, 4.02, "③", "Modality Drop + Loss",
        [
            "Modality Drop: 28% ảnh + 28% chữ nhiễu",
            "Mặt nạ nhánh phụ bảo vệ kênh sạch",
            "NAM-Loss = SCE + hạ trọng số sau Warmup",
        ],
        "α = 0,65 · β = 0,35 · γ = 1,2",
        ICTU_GOLD, GOLD_TINT,
    )

    # ==================================================================
    # SLIDE 7: Dữ liệu thực nghiệm & Kiểm toán 0% rò rỉ (Split Layout)
    # ==================================================================
    s7 = _add_slide(
        prs,
        "6. Bộ dữ liệu thực nghiệm & Kiểm toán 0% rò rỉ",
        "[Dương Công Lực — 1 phút]\n"
        "Nhóm đánh giá trên 2 bộ dữ liệu thực tế: Amazon Berkeley Objects (25.860 cặp, 222 danh mục) và Lazada Việt Nam 2024 (400 cặp, 5 ngành hàng). "
        "Khi kiểm toán dữ liệu gốc ABO bằng mã tự động, nhóm phát hiện và loại bỏ 33 mã sản phẩm bị trùng giữa train và test ban đầu, "
        "bảo đảm độ giao thoa item_id giữa các tập bằng đúng 0%.",
    )
    _add_pill(
        s7, 0.42, 0.76, 3.98, 0.56,
        "Kiểm toán ABO: Loại 33 mã trùng → 0% rò rỉ",
        fill=RED_TINT, fg=ICTU_RED, font_sz=10.5,
    )
    _add_table(
        s7, 0.42, 1.48, 3.98, 2.55,
        ["Tập dữ liệu", "Số cặp", "Đặc điểm"],
        [
            ["ABO Train", "16.000", "11.291 SP · Khớp scaler"],
            ["ABO Val", "2.048", "Chọn ngưỡng F1 tối ưu"],
            ["ABO Test", "7.812", "1.318 Hard Negatives"],
            ["Lazada VN", "400", "200 SP · 5 ngành VN"],
        ],
        col_widths=[1.22, 0.80, 1.96],
        font_sz=10.2,
        highlight_rows={3},
    )
    _add_pill(
        s7, 0.42, 4.22, 3.98, 0.52,
        "GPU: NVIDIA RTX 4050 (6 GB VRAM)",
        fill=ICTU_LIGHT, fg=ICTU_BLUE, font_sz=10.5,
    )
    _add_picture_fit(s7, FIGURES_DIR / "fig1_eda_dataset.png", 4.50, 0.70, 5.20, 4.15)

    # ==================================================================
    # SLIDE 8: Kết quả 1 — Benchmark 8 mô hình trên tập sạch
    # ==================================================================
    s8 = _add_slide(
        prs,
        "7. Kết quả 1: So sánh 8 mô hình trên tập sạch (95% CI)",
        "[Lê Mạnh Thắng — 1 phút]\n"
        "Trên 7.812 cặp kiểm thử sạch ABO, NAM-PM Full đạt F1 = 0,9643 (95% Bootstrap CI [0,9599; 0,9681]) và ROC-AUC = 0,9926, "
        "vượt có ý nghĩa thống kê toàn bộ mô hình đơn phương thức và ghép nối tĩnh Naive Fusion (0,9533). "
        "Chuỗi Ablation chứng minh mỗi thành phần (Gate → QCA-Gate + Bridge → SCE) đều đóng góp tăng điểm. "
        "Lưu ý TF-IDF (0,9901) chỉ cao trên ABO sạch do trùng cửa sổ từ nguyên gốc nhưng gãy hoàn toàn khi nhiễu/spam.",
    )
    _add_picture_fit(s8, FIGURES_DIR / "fig3_clean_benchmark.png", 0.35, 0.70, 6.05, 4.15)
    _add_kpi(s8, 6.55, 0.78, 3.00, 1.05, "F1 = 0,9643", "ROC-AUC 0,9926 · 95% CI", ICTU_GREEN, GREEN_TINT, val_sz=24.0)
    _add_kpi(s8, 6.55, 1.98, 3.00, 1.00, "+1,1% → +10,6%", "Vượt Naive & đơn phương thức", ICTU_BLUE, ICTU_LIGHT, val_sz=21.0)
    _add_kpi(s8, 6.55, 3.12, 3.00, 0.95, "0,007 ms / cặp", "1,13M tham số · Ablation tăng đều", ICTU_GOLD, GOLD_TINT, val_sz=20.0)
    tb8 = s8.shapes.add_textbox(Inches(6.55), Inches(4.18), Inches(3.02), Inches(0.68))
    tf8 = tb8.text_frame
    tf8.word_wrap = True
    p8 = tf8.paragraphs[0]
    r8 = p8.add_run()
    r8.text = "*TF-IDF cao ở ABO sạch do trùng cửa sổ từ, gãy khi spam/mất chữ/tiếng Việt."
    r8.font.name = FONT_MAIN
    r8.font.size = PptPt(9.5)
    r8.font.italic = True
    r8.font.color.rgb = MUTED

    # ==================================================================
    # SLIDE 9: Kết quả 2 — Stress-Test nhiễu đầu vào 0% → 50%
    # ==================================================================
    s9 = _add_slide(
        prs,
        "8. Kết quả 2: Stress-Test nhiễu đầu vào (0% → 50%)",
        "[Lê Mạnh Thắng — 1 phút]\n"
        "Đường xanh đậm của NAM-PM luôn nằm trên cùng và phẳng hơn hẳn mọi mô hình khác ở cả 3 kịch bản nhiễu. "
        "Tại mức 50% nhiễu hỗn hợp đa phương thức, Naive Fusion tụt 6,98% xuống 0,8835, trong khi NAM-PM giữ vững 0,9458 (+6,23% so với Naive "
        "và +3,52% so với đối chứng Naive+NoiseAug), chứng minh lợi ích vượt trội đến từ kiến trúc QCA-Gate.",
    )
    _add_picture_fit(s9, FIGURES_DIR / "fig4_input_noise_curves.png", 0.35, 0.68, 9.30, 3.04)
    _add_kpi(s9, 0.45, 3.84, 2.90, 0.98, "0,9458 (+6,23%)", "Nhiễu hỗn hợp 50%", ICTU_GREEN, GREEN_TINT, val_sz=20.0)
    _add_kpi(s9, 3.55, 3.84, 2.90, 0.98, "0,9575 (+3,00%)", "Nhiễu Hình ảnh 50%", ICTU_BLUE, ICTU_LIGHT, val_sz=20.0)
    _add_kpi(s9, 6.65, 3.84, 2.90, 0.98, "0,9292 (+9,65%)", "Nhiễu Văn bản 50%", ICTU_GOLD, GOLD_TINT, val_sz=20.0)

    # ==================================================================
    # SLIDE 10: Điểm nhấn cốt lõi — Cơ chế tự thích nghi QCA-Gate
    # ==================================================================
    s10 = _add_slide(
        prs,
        "9. Điểm nhấn cốt lõi: Tự điều chỉnh trọng số QCA-Gate",
        "[Lê Thanh An — 1 phút 15 giây]\n"
        "Đây là biểu đồ chứng minh trực quan nhất cơ chế thích nghi nhiễu của đề tài. "
        "Khi ảnh dính Banner khuyến mãi hoặc Mất ảnh, QCA-Gate lập tức hạ trọng số ảnh xuống 17,4%–17,6% và dồn trên 82% sang văn bản. "
        "Ngược lại khi tiêu đề bị Spam SEO hoặc Thiếu chữ, cổng đẩy trọng số ảnh lên 71,0%–91,7%, giúp F1 vượt Naive Fusion tới +30,02% "
        "và thậm chí vượt luôn mô hình thuần ảnh Image-Only (0,8584) nhờ nhánh cầu nối Cross-Modal Bridge.",
    )
    _add_picture_fit(s10, FIGURES_DIR / "fig5_adaptive_gate_behavior.png", 0.32, 0.66, 6.45, 4.22)
    _add_kpi(s10, 6.88, 0.78, 2.68, 1.15, "+30,02% F1", "Spam SEO (0,8925 vs 0,5922)", ICTU_GREEN, GREEN_TINT, val_sz=23.0)
    _add_kpi(s10, 6.88, 2.12, 2.68, 1.15, "g_img ↓ 17,4%", "Banner KM → dồn 82,6% sang chữ", ICTU_GOLD, GOLD_TINT, val_sz=22.0)
    _add_kpi(s10, 6.88, 3.46, 2.68, 1.25, "g_img ↑ 91,7%", "Thiếu chữ → vượt Image-Only\nnhờ Cross-Modal Bridge", ICTU_BLUE, ICTU_LIGHT, val_sz=22.0)

    # ==================================================================
    # SLIDE 11: Kết quả 4 — Chống chịu nhiễu nhãn huấn luyện 0% → 30%
    # ==================================================================
    s11 = _add_slide(
        prs,
        "10. Kết quả 4: Chống chịu nhiễu nhãn huấn luyện (0% → 30%)",
        "[Lê Mạnh Thắng — 45 giây]\n"
        "Khi đảo ngược ngẫu nhiên tới 30% nhãn tập huấn luyện, mô hình Naive BCE suy giảm mạnh do ghi nhớ nhãn sai. "
        "NAM-PM Full kết hợp Symmetric Cross-Entropy và Warmup Confidence Re-weighting dẫn đầu trên mọi mức nhiễu nhãn "
        "(đạt 0,9233 so với 0,8886 của Naive BCE ở kịch bản khắc nghiệt 30% nhãn sai + 30% nhiễu đầu vào).",
    )
    _add_picture_fit(s11, FIGURES_DIR / "fig6_label_noise_robustness.png", 0.35, 0.68, 9.30, 2.86)
    _add_table(
        s11, 0.55, 3.64, 8.90, 1.18,
        ["Nhiễu nhãn Train", "Naive BCE (Mix 30%)", "NAM-PM SCE (Mix 30%)", "Cải thiện"],
        [
            ["0% (Sạch)", "0,9065", "0,9528", "+4,63%"],
            ["20% nhãn sai", "0,8910", "0,9404", "+4,94%"],
            ["30% nhãn sai", "0,8886", "0,9233", "+3,47%"],
        ],
        col_widths=[2.10, 2.30, 2.50, 2.00],
        font_sz=10.5,
        highlight_rows={2},
    )

    # ==================================================================
    # SLIDE 12: Phân tích lỗi & 4 Tình huống thực tế (Pure Visual Gallery)
    # ==================================================================
    s12 = _add_slide(
        prs,
        "11. Phân tích lỗi & 4 Tình huống thực tế (Case Studies)",
        "[Nguyễn Tuấn Vũ — 1 phút]\n"
        "Bên trái: Ma trận nhầm lẫn và độ chính xác theo độ khó cặp (nhiễu 30%), NAM-PM tăng +5,79% ở cặp dương và +3,11% ở cặp phủ định khó cùng hãng. "
        "Bên phải là 4 cặp sản phẩm thật: (1) Ảnh bị dán Banner → NAM-PM hạ ảnh còn 8% đoán đúng; (2) Tiêu đề spam → đẩy ảnh 75% đoán đúng; "
        "(3) Phân biệt chuẩn cặp cùng hãng AmazonBasics; (4) Ca lỗi trung thực: combo 3 chai dầu xả so với 1 chai lẻ do bao bì giống hệt nhau.",
    )
    _add_picture_fit(s12, FIGURES_DIR / "fig7_error_analysis_confusion_calibration.png", 0.30, 0.66, 4.45, 3.74)
    _add_picture_fit(s12, FIGURES_DIR / "fig8_case_studies.png", 4.80, 0.66, 4.90, 3.74)
    _add_pill(
        s12, 0.45, 4.48, 5.45, 0.38,
        "✓ Phục hồi Banner (g_img = 8%) · Spam SEO (g_img = 75%) · Cặp khó +3,1%",
        fill=GREEN_TINT, fg=ICTU_GREEN, font_sz=10.0,
    )
    _add_pill(
        s12, 6.02, 4.48, 3.55, 0.38,
        "× Ca lỗi: Combo 3 chai vs 1 chai (Pack-of-N)",
        fill=RED_TINT, fg=ICTU_RED, font_sz=10.0,
    )

    # ==================================================================
    # SLIDE 13: Kiểm thử Zero-Shot trên Lazada Việt Nam 2024
    # ==================================================================
    s13 = _add_slide(
        prs,
        "12. Kiểm thử Zero-Shot: Lazada Việt Nam (2024)",
        "[Nguyễn Tuấn Vũ — 1 phút]\n"
        "Để kiểm chứng trực tiếp trên sàn TMĐT Việt Nam, nhóm chạy Zero-Shot (không huấn luyện lại) trên 200 sản phẩm thật (400 cặp, 5 ngành hàng) "
        "từ Lazada Việt Nam 2024 qua Multilingual CLIP. Kết quả rất nổi bật: Naive Fusion sụp đổ ROC-AUC xuống 0,42–0,49, trong khi NAM-PM "
        "duy trì ROC-AUC = 0,9099 (tới 0,9466 khi mất ảnh), tăng +10,72% F1 dưới Spam SEO tiếng Việt và QCA-Gate vẫn dịch chuyển cực chuẩn (15,0% ↔ 86,8%).",
    )
    _add_picture_fit(s13, FIGURES_DIR / "fig9_vn_lazada_zeroshot.png", 0.32, 0.66, 6.25, 4.20)
    _add_kpi(s13, 6.72, 0.78, 2.84, 1.08, "AUC = 0,9099", "vs Naive sụp 0,4586", ICTU_GREEN, GREEN_TINT, val_sz=22.0)
    _add_kpi(s13, 6.72, 2.02, 2.84, 1.08, "+10,72% F1", "Spam SEO tiếng Việt (0,7727)", ICTU_GOLD, GOLD_TINT, val_sz=22.0)
    _add_kpi(s13, 6.72, 3.26, 2.84, 0.96, "15,0% ↔ 86,8%", "QCA-Gate Zero-Shot ổn định", ICTU_BLUE, ICTU_LIGHT, val_sz=20.0)
    _add_pill(s13, 6.72, 4.36, 2.84, 0.42, "200 SP thật · 5 ngành · Zero-Shot", fill=CARD_BG, fg=MUTED, font_sz=10.0, bold=False)

    # ==================================================================
    # SLIDE 14: Ứng dụng Web Demo Shopee/Lazada (REAL SCREENSHOT!)
    # ==================================================================
    s14 = _add_slide(
        prs,
        "13. Ứng dụng Web Demo Shopee / Lazada Việt Nam",
        "[Nguyễn Tuấn Vũ — 1 phút]\n"
        "Bên trái là ảnh chụp thực tế giao diện Web Demo Gradio đang chạy kiểm thử sản phẩm Chảo chống dính SUNHOUSE từ Lazada Việt Nam "
        "khi bị phủ Banner khuyến mãi Shopee/LazMall: NAM-PM dự đoán KHỚP 99,9% và hiển thị minh bạch trọng số QCA-Gate. "
        "Ứng dụng gồm 3 Tab, khởi chạy 1 chạm qua Mo_Demo_Nhom14.bat và có link công khai cho nhóm cùng kiểm thử.",
    )
    _add_picture_fit(s14, FIGURES_DIR / "demo_ui_screenshot.png", 0.38, 0.72, 6.00, 4.10, border=ICTU_BLUE)
    _add_accent_card(
        s14, 6.58, 0.76, 2.98, 1.08,
        "Tab 1 — Test Shopee / Lazada",
        ["Tải ảnh & tiêu đề tiếng Việt", "Mô phỏng nhiễu & xem QCA-Gate"],
        accent=ICTU_BLUE, fill=ICTU_LIGHT, title_sz=12.0, body_sz=10.5,
    )
    _add_accent_card(
        s14, 6.58, 1.98, 2.98, 1.00,
        "Tab 2 — Kết quả & Báo cáo",
        ["Thư viện 9 biểu đồ 300 DPI", "Tải trực tiếp báo cáo"],
        accent=ICTU_GREEN, fill=GREEN_TINT, title_sz=12.0, body_sz=10.5,
    )
    _add_accent_card(
        s14, 6.58, 3.12, 2.98, 0.98,
        "Tab 3 — Góp ý Nhóm 14",
        ["Cả 4 thành viên cùng thử", "Thu thập nhận xét → lưu JSON"],
        accent=ICTU_GOLD, fill=GOLD_TINT, title_sz=12.0, body_sz=10.5,
    )
    _add_pill(s14, 6.58, 4.24, 2.98, 0.54, "▶  1-Click: Mo_Demo_Nhom14.bat", fill=ICTU_GREEN, fg=WHITE, font_sz=11.0)

    # ==================================================================
    # SLIDE 15: Duyệt tiến độ 5 giai đoạn (Visual Roadmap + Clean Table)
    # ==================================================================
    s15 = _add_slide(
        prs,
        "14. Duyệt tiến độ 5 giai đoạn — Nhóm 14 (100%)",
        "[Lê Thanh An — 1 phút]\n"
        "Cả 5 giai đoạn thực hiện của Nhóm 14 đều hoàn thành 100% kèm đầy đủ minh chứng mã nguồn, dữ liệu, báo cáo và Demo ngay trong thư mục dự án. "
        "Các sự cố kỹ thuật (33 mã trùng ABO, lỗi vị trí tham số nhiễu nhãn, lỗi tải mô hình trên Windows) đều đã được rà soát và xử lý triệt để.",
    )
    # Top visual chevron roadmap
    for i in range(5):
        lx = 0.45 + i * 1.85
        _add_pill(s15, lx, 0.74, 1.62, 0.44, f"GĐ {i+1}  ✓ 100%", fill=ICTU_GREEN, fg=WHITE, font_sz=10.5)
        if i < 4:
            _add_arrow_right(s15, lx + 1.65, 0.85, 0.17, 0.22, color=ICTU_BLUE)

    _add_table(
        s15, 0.45, 1.34, 9.10, 2.75,
        ["GĐ", "Hạng mục trọng tâm", "Minh chứng bàn giao", "Phụ trách", "Tiến độ"],
        [
            ["GĐ 1", "Dữ liệu ABO (0% rò rỉ)", "Loại 33 mã trùng · 25.860 cặp", "An, Lực", "100%"],
            ["GĐ 2", "Nhiễu TMĐT & CLIP GPU", "4 dạng nhiễu · 12 tín hiệu", "Lực, Thắng", "100%"],
            ["GĐ 3", "Kiến trúc NAM-PM", "8 mô hình · F1 = 0,9643", "An, Thắng", "100%"],
            ["GĐ 4", "Stress-Test & Lazada VN", "Nhiễu 0–50% · 400 cặp VN", "Cả 4 TV", "100%"],
            ["GĐ 5", "Demo, LaTeX & Slide", "Gradio · PDF 50tr · 36 trích dẫn", "Vũ, An", "100%"],
        ],
        col_widths=[0.65, 2.35, 3.45, 1.60, 1.05],
        font_sz=10.5,
        highlight_rows={4},
    )
    _add_pill(
        s15, 0.45, 4.28, 9.10, 0.50,
        "✓ Trọn bộ bàn giao trong thư mục: Code · Data (ABO + Lazada VN) · LaTeX (36 IEEE) · Demo · Báo cáo tiến độ",
        fill=ICTU_LIGHT, fg=ICTU_BLUE, font_sz=10.5,
    )

    # ==================================================================
    # SLIDE 16: Kết luận & Hướng phát triển (Hero Metrics + 2 Crisp Cards)
    # ==================================================================
    s16 = _add_slide(
        prs,
        "15. Kết luận & Hướng phát triển",
        "[Lê Thanh An — 1 phút]\n"
        "Tổng kết 4 kết quả lớn nhất của NAM-PM: F1 0,9643 trên tập sạch, 0,9458 ở 50% nhiễu hỗn hợp, +30,02% dưới spam SEO, và ROC-AUC 0,9099 Zero-Shot "
        "trên Lazada Việt Nam 2024. Nhóm cũng chỉ rõ 3 hạn chế còn tồn tại và 3 hướng mở rộng khả thi cho triển khai sản phẩm thực tế.",
    )
    # Top 4 hero metric strip
    _add_kpi(s16, 0.45, 0.76, 2.15, 1.02, "0,9643", "F1 ABO sạch", ICTU_BLUE, ICTU_LIGHT, val_sz=23.0)
    _add_kpi(s16, 2.77, 0.76, 2.15, 1.02, "+6,23%", "Nhiễu hỗn hợp 50%", ICTU_GREEN, GREEN_TINT, val_sz=23.0)
    _add_kpi(s16, 5.09, 0.76, 2.15, 1.02, "+30,02%", "Chống Spam SEO", ICTU_GOLD, GOLD_TINT, val_sz=23.0)
    _add_kpi(s16, 7.41, 0.76, 2.15, 1.02, "0,9099", "AUC Lazada VN '24", ICTU_MID, ICTU_LIGHT, val_sz=23.0)

    _add_accent_card(
        s16, 0.45, 2.02, 4.40, 2.74,
        "Hạn chế cần khắc phục",
        [
            "Biến thể đóng gói (combo 3 vs 1 chai)",
            "Mất đồng thời cả ảnh lẫn tiêu đề",
            "Lệch ngưỡng khi Zero-Shot tiếng Việt",
        ],
        accent=ICTU_RED, fill=RED_TINT, title_sz=14.0, body_sz=12.5,
    )
    _add_accent_card(
        s16, 5.15, 2.02, 4.40, 2.74,
        "Hướng phát triển tiếp theo",
        [
            "Tinh chỉnh LoRA [33] trên 10K cặp VN",
            "Tích hợp OCR bao bì & thuộc tính SKU",
            "Truy hồi 2 tầng FAISS [35] + Conformal [34]",
        ],
        accent=ICTU_GREEN, fill=GREEN_TINT, title_sz=14.0, body_sz=12.5,
    )

    # ==================================================================
    # SLIDE 17: Closing / Live Demo / Q&A on Official ICTU Titelfolie
    # ==================================================================
    s17 = prs.slides.add_slide(prs.slide_layouts[0])
    ph_t17 = s17.placeholders[0]
    ph_t17.left = Inches(0.50)
    ph_t17.top = Inches(1.85)
    ph_t17.width = Inches(9.00)
    ph_t17.height = Inches(1.10)
    ph_t17.text = "TRÂN TRỌNG CẢM ƠN!"
    ph_t17.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for p in ph_t17.text_frame.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.name = FONT_MAIN
            r.font.size = PptPt(32.0)
            r.font.bold = True
            r.font.color.rgb = ICTU_BLUE

    _add_rect(s17, 3.80, 3.02, 2.40, 0.05, fill=ICTU_GREEN, line=None, rounded=False)

    ph_s17 = s17.placeholders[1]
    ph_s17.left = Inches(1.00)
    ph_s17.top = Inches(3.25)
    ph_s17.width = Inches(8.00)
    ph_s17.height = Inches(1.55)
    ph_s17.text = (
        "MỜI THẦY VÀ CÁC BẠN THEO DÕI DEMO TRỰC TIẾP & ĐẶT CÂU HỎI (Q&A)\n\n"
        "Nhóm 14  —  Học phần Học máy  —  Khoa CNTT, ICTU"
    )
    for idx, p in enumerate(ph_s17.text_frame.paragraphs):
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            r.font.name = FONT_MAIN
            r.font.size = PptPt(14.5 if idx == 0 else 12.0)
            r.font.bold = idx == 0
            r.font.color.rgb = ICTU_GREEN if idx == 0 else DARK

    _set_notes(
        s17,
        "[Lê Thanh An & Nguyễn Tuấn Vũ]\n"
        "Nhóm 14 xin trân trọng cảm ơn thầy Trần Quang Quý và các bạn đã lắng nghe. "
        "Sau đây bạn Nguyễn Tuấn Vũ sẽ chạy Demo trực tiếp ứng dụng đối khớp sản phẩm Shopee/Lazada (Mo_Demo_Nhom14.bat) "
        "và nhóm rất mong nhận được các câu hỏi phản biện từ thầy và lớp!",
    )

    out_pptx = PRES_DIR / "ThuyetTrinh_Nhom14_NAM_PM.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def build_script_and_qa() -> Tuple[Path, Path]:
    md = """# KỊCH BẢN THUYẾT TRÌNH CHI TIẾT & BỘ CÂU HỎI PHẢN BIỆN (Q&A)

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
> **Trả lời chuẩn:** Vì trong kịch bản thực tế có tính bất đối xứng (một shop đăng thiếu tiêu đề nhưng tin đăng chuẩn đối diện vẫn có đủ ảnh và tiêu đề). Nhờ nhánh **Cross-Modal Bridge** tận dụng không gian ngữ nghĩa chung của CLIP, NAM-PM không chỉ so ảnh với ảnh ($e_{I_1} \\leftrightarrow e_{I_2}$) mà còn đối chiếu chéo **ảnh của tin đăng mất chữ với tiêu đề sạch của tin đăng kia** ($e_{I_2} \\leftrightarrow e_{T_1}$), mang lại thêm thông tin ngữ nghĩa mà mô hình chỉ dùng ảnh không có.

### Câu 4: *Tại sao phải chia tập Train/Val/Test theo `item_id` thay vì `train_test_split` ngẫu nhiên trên bảng các cặp?*
> **Trả lời chuẩn:** Nếu chia ngẫu nhiên theo cặp, cùng một sản phẩm A có thể xuất hiện trong cặp `(A, B)` ở Train và `(A, C)` ở Test, khiến mô hình học thuộc lòng đặc trưng riêng của sản phẩm A (data leakage) và tạo ra điểm số ảo. Khi kiểm toán bộ ABO gốc, nhóm thậm chí phát hiện 33 `item_id` bị trùng giữa Train/Test công bố ban đầu và đã loại bỏ triệt để để đảm bảo độ giao thoa bằng **0**.

### Câu 5: *12 tín hiệu chất lượng nội tại $q_I, q_T$ có dùng thông tin nhãn hay biết trước loại nhiễu không?*
> **Trả lời chuẩn:** Hoàn toàn **không**. Toàn bộ 6 tín hiệu ảnh (phương sai Laplacian đo độ nét, độ bão hòa dải viền 18% bắt banner, cờ ảnh phẳng, entropy...) và 6 tín hiệu chữ (độ dài, tỷ lệ từ khóa spam, mã số, đa dạng từ) đều tính trực tiếp từ đầu vào thô lúc suy luận với chi phí dưới 1 ms, hoàn toàn không dùng nhãn và không biết trước loại nhiễu. Bộ chuẩn hóa `StandardScaler` cũng chỉ khớp duy nhất trên tập Train.

### Câu 6: *Hàm mất mát `NAM-Loss` chống nhiễu nhãn bằng cơ chế toán học nào?*
> **Trả lời chuẩn:** Kết hợp 2 lớp bảo vệ: (1) **Symmetric Cross-Entropy (SCE)** bổ sung thành phần Reverse Cross-Entropy bị chặn cận trên để hạn chế gradient bùng nổ khi nhãn bị đảo ngược; (2) **Warmup Confidence Re-weighting** tận dụng hiện tượng *early-learning*: sau 4 epoch đầu học quy luật sạch, các mẫu có mất mát vượt xa trung vị mini-batch (nghi ngờ là nhãn sai) bị giảm trọng số theo hàm mũ $w_i = \\text{clip}(\\exp(-\\gamma \\max(0, \\ell_i - \\mu_{\\text{med}})), 0{,}15, 1{,}0)$. Kết quả ở 30% nhãn sai + 30% nhiễu đầu vào, NAM-PM giữ F1 = 0,9233 (cao hơn Naive BCE +3,47%).

### Câu 7: *Vì sao khi đánh giá Zero-Shot trên Lazada Việt Nam 2024, ROC-AUC đạt tới 0,91 nhưng F1 chỉ khoảng 0,75–0,77?*
> **Trả lời chuẩn:** Đây là hiện tượng dịch chuyển phân phối xác suất khi chuyển miền Zero-Shot từ tiếng Anh (ABO) sang tiếng Việt (Lazada VN qua `clip-ViT-B-32-multilingual-v1`). ROC-AUC = 0,9099 (so với Naive Fusion sụp xuống 0,4586) chứng tỏ NAM-PM vẫn xếp hạng tách biệt sản phẩm khớp/khác rất tốt; F1 thấp hơn chỉ do nhóm giữ nguyên ngưỡng cố định `0,56` từ tập ABO tiếng Anh mà chưa hiệu chỉnh ngưỡng trên tập tiếng Việt. Trong thực tế chỉ cần vài trăm cặp validation tiếng Việt để hiệu chỉnh ngưỡng hoặc tinh chỉnh nhẹ LoRA là F1 tăng sát ngưỡng ROC-AUC.

### Câu 8: *Nếu CẢ ảnh lẫn tiêu đề của cùng một tin đăng đều bị phá hủy hoàn toàn thì mô hình xử lý thế nào?*
> **Trả lời chuẩn:** Khi cả hai phương thức cùng mất thông tin, đây là giới hạn lý thuyết của mọi mô hình 2 kênh. Hướng giải quyết nhóm đề xuất ở Chương 5 là bổ sung phương thức thứ 3 (thuộc tính bảng: giá bán, mã vạch GTIN, dung tích, thương hiệu) kết hợp ước lượng độ bất định (*Conformal / Evidential*) để tự động chuyển các ca bất định cao cho kiểm duyệt viên.

### Câu 9: *Ca lỗi combo 3 chai vs 1 chai dầu xả (Tình huống 4) giải quyết ra sao?*
> **Trả lời chuẩn:** Biểu diễn toàn cục của CLIP nhạy về loại sản phẩm và thương hiệu nhưng kém nhạy với chữ số đóng gói nhỏ (*"Pack of 3"* vs *"1 chai"*). Cách khắc phục triệt để là kết hợp một mô-đun trích xuất thực thể định lượng từ văn bản/OCR trên ảnh (số lượng, dung tích ml/g, dung lượng GB) thành một đặc trưng chênh lệch số học tường minh đưa vào tầng phân lớp cuối.

### Câu 10: *Mô hình có chạy được trên hệ thống TMĐT hàng triệu sản phẩm theo thời gian thực không?*
> **Trả lời chuẩn:** Hoàn toàn khả thi theo kiến trúc 2 tầng tiêu chuẩn công nghiệp: Tầng 1 lưu sẵn vector CLIP 512 chiều vào cơ sở dữ liệu vector (FAISS) để truy hồi Top-20 ứng viên gần nhất trong vài mili-giây; Tầng 2 chạy **NAM-PM** xếp hạng lại Top-20 ứng viên với độ trễ chỉ **0,007 ms/cặp** (~0,14 ms cho 20 cặp trên GPU), đáp ứng dư sức yêu cầu thời gian thực.
"""
    md_path = PRES_DIR / "Kich_ban_Thuyet_trinh_va_QA.md"
    md_path.write_text(md, encoding="utf-8")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.3)
        sec.right_margin = Cm(2.0)
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(11.5)

    for line in md.splitlines():
        if line.startswith("# "):
            p = doc.add_heading(line[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            r = p.add_run(line[2:].replace("**", ""))
            r.italic = True
            r.font.color.rgb = DocRGB(6, 61, 121)
        elif line.strip() and not line.startswith("---") and not line.startswith("| :---"):
            doc.add_paragraph(line.replace("**", "").replace("`", ""))

    docx_path = PRES_DIR / "Kich_ban_Thuyet_trinh_va_QA.docx"
    doc.save(docx_path)
    return md_path, docx_path


def main() -> None:
    pptx_path = build_pptx()
    md_path, docx_path = build_script_and_qa()
    print(f"[Presentation] Built ICTU Minimal-Text Slide Deck (17 slides): {pptx_path}")
    print(f"[Presentation] Built Speaking Script & Q&A: {md_path} | {docx_path}")


if __name__ == "__main__":
    main()
