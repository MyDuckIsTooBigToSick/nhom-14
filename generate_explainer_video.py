"""Generate a comprehensive Zero-to-Hero Study Handbook (.md + .docx) AND a Full HD
(1920x1080) Vietnamese-narrated explainer video (.mp4) with synced sentence captions
for Group 14's Machine Learning project (NAM-PM).

Everything is explained from scratch: what LaTeX is, what each project folder/file does,
how the NAM-PM AI architecture works in plain language, how to read the charts, how to
run the Shopee/Lazada Demo, and a 3-day study roadmap to present & defend confidently.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Tuple

import imageio_ffmpeg
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor as DocRGB
from gtts import gTTS
from mutagen.mp3 import MP3
from PIL import Image, ImageDraw, ImageFont

from src.config import FIGURES_DIR, ROOT_DIR

OUT_DIR = ROOT_DIR / "video_huong_dan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
ATEMPO = 1.12  # Crisp, natural Vietnamese lecture pace

# Palette (ICTU Modern Clean)
C_NAVY = (6, 61, 121)
C_BLUE = (14, 90, 168)
C_BLUE_BG = (233, 242, 252)
C_GREEN = (0, 132, 57)
C_GREEN_BG = (230, 246, 237)
C_RED = (185, 39, 0)
C_RED_BG = (253, 238, 234)
C_GOLD = (185, 112, 0)
C_GOLD_BG = (255, 245, 228)
C_CANVAS = (246, 248, 252)
C_WHITE = (255, 255, 255)
C_DARK = (28, 34, 43)
C_MUTED = (92, 102, 116)
C_BORDER = (212, 218, 226)
C_SUB_BG = (15, 27, 45)
C_PROG_BG = (35, 52, 74)
C_PROG_FG = (0, 178, 86)

FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_B = r"C:\Windows\Fonts\consolab.ttf"


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        path = FONT_MONO_B if bold else FONT_MONO
    else:
        path = FONT_BOLD if bold else FONT_REG
    return ImageFont.truetype(path, size)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    lines: List[str] = []
    for raw_para in text.split("\n"):
        words = raw_para.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            test = cur + " " + w
            if draw.textlength(test, font=fnt) <= max_w:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    max_w: int,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    line_gap: int = 10,
    align: str = "left",
) -> int:
    lines = wrap_text(draw, text, fnt, max_w)
    cy = y
    bbox = fnt.getbbox("Ag")
    lh = (bbox[3] - bbox[1]) + line_gap
    for ln in lines:
        tw = draw.textlength(ln, font=fnt)
        if align == "center":
            tx = x + (max_w - tw) / 2
        elif align == "right":
            tx = x + max_w - tw
        else:
            tx = x
        draw.text((tx, cy), ln, font=fnt, fill=fill)
        cy += lh
    return cy


def draw_round_box(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] | None = None,
    width: int = 3,
    radius: int = 20,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width if outline else 0)


def draw_card(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    bullets: List[str],
    accent: Tuple[int, int, int],
    bg: Tuple[int, int, int] = C_WHITE,
    title_sz: int = 29,
    body_sz: int = 24,
) -> None:
    draw_round_box(draw, (x, y, x + w, y + h), fill=bg, outline=C_BORDER, width=2, radius=18)
    # Left accent stripe
    draw.rounded_rectangle((x, y, x + 14, y + h), radius=6, fill=accent)
    draw.rectangle((x + 8, y, x + 14, y + h), fill=accent)

    f_t = font(title_sz, bold=True)
    f_b = font(body_sz, bold=False)
    cy = draw_text_block(draw, x + 34, y + 24, w - 54, title, f_t, accent, line_gap=8)
    cy += 12
    for b in bullets:
        cy = draw_text_block(draw, x + 34, cy, w - 54, f"•  {b}", f_b, C_DARK, line_gap=8)
        cy += 10


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    fill: Tuple[int, int, int],
    fg: Tuple[int, int, int] = C_WHITE,
    sz: int = 24,
    bold: bool = True,
) -> None:
    draw_round_box(draw, (x, y, x + w, y + h), fill=fill, outline=None, radius=16)
    f = font(sz, bold=bold)
    lines = wrap_text(draw, text, f, w - 24)
    bbox = f.getbbox("Ag")
    lh = (bbox[3] - bbox[1]) + 6
    total_h = len(lines) * lh - 6
    cy = y + (h - total_h) / 2
    for ln in lines:
        tw = draw.textlength(ln, font=f)
        draw.text((x + (w - tw) / 2, cy), ln, font=f, fill=fg)
        cy += lh


def draw_kpi(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    val: str,
    lbl: str,
    accent: Tuple[int, int, int],
    bg: Tuple[int, int, int],
    val_sz: int = 44,
    lbl_sz: int = 21,
) -> None:
    draw_round_box(draw, (x, y, x + w, y + h), fill=bg, outline=accent, width=3, radius=18)
    fv = font(val_sz, bold=True)
    fl = font(lbl_sz, bold=False)
    vw = draw.textlength(val, font=fv)
    draw.text((x + (w - vw) / 2, y + 20), val, font=fv, fill=accent)
    draw_text_block(draw, x + 16, y + 24 + val_sz + 14, w - 32, lbl, fl, C_DARK, line_gap=6, align="center")


def paste_fit(canvas: Image.Image, img_path: Path, x: int, y: int, max_w: int, max_h: int, border: Tuple[int, int, int] | None = C_BORDER) -> None:
    if not img_path.exists():
        return
    with Image.open(img_path) as raw:
        im = raw.convert("RGB")
        iw, ih = im.size
        ratio = iw / ih
        nw, nh = max_w, int(max_w / ratio)
        if nh > max_h:
            nh = max_h
            nw = int(max_h * ratio)
        im_res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        px = x + (max_w - nw) // 2
        py = y + (max_h - nh) // 2
        if border is not None:
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((px - 4, py - 4, px + nw + 4, py + nh + 4), fill=C_WHITE, outline=border, width=3)
        canvas.paste(im_res, (px, py))


def make_base_frame(chapter_idx: int, total_chapters: int, title: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), C_CANVAS)
    draw = ImageDraw.Draw(img)
    # Top ICTU navy bar
    draw.rectangle((0, 0, W, 108), fill=C_NAVY)
    draw.rectangle((0, 108, W, 114), fill=C_GREEN)

    # Chapter pill
    draw_pill(draw, 50, 26, 210, 56, f"PHẦN {chapter_idx:02d} / {total_chapters:02d}", fill=C_GREEN, fg=C_WHITE, sz=24)

    # Title
    draw.text((290, 28), title, font=font(37, bold=True), fill=C_WHITE)

    # Right tag
    tag = "HỌC MÁY · NHÓM 14 · ICTU"
    ft = font(21, bold=True)
    tw = draw.textlength(tag, font=ft)
    draw.text((W - tw - 50, 40), tag, font=ft, fill=(185, 215, 245))
    return img, draw


def add_caption_and_progress(base_img: Image.Image, caption: str, seg_idx: int, total_segs: int) -> Image.Image:
    img = base_img.copy()
    draw = ImageDraw.Draw(img)

    # Subtitle bar
    draw.rectangle((0, 912, W, 1068), fill=C_SUB_BG)
    draw.rectangle((0, 912, W, 916), fill=C_BLUE)

    f_sub = font(30, bold=False)
    lines = wrap_text(draw, caption, f_sub, W - 160)
    if len(lines) > 3:
        f_sub = font(26, bold=False)
        lines = wrap_text(draw, caption, f_sub, W - 140)
    bbox = f_sub.getbbox("Ag")
    lh = (bbox[3] - bbox[1]) + 10
    total_h = len(lines) * lh - 10
    cy = 916 + (152 - total_h) / 2
    for ln in lines:
        tw = draw.textlength(ln, font=f_sub)
        draw.text(((W - tw) / 2, cy), ln, font=f_sub, fill=C_WHITE)
        cy += lh

    # Progress bar at very bottom
    draw.rectangle((0, 1068, W, 1080), fill=C_PROG_BG)
    prog_w = int(W * (seg_idx + 1) / total_segs)
    draw.rectangle((0, 1068, prog_w, 1080), fill=C_PROG_FG)
    return img


# ==============================================================================
# SCENE VISUAL BUILDERS (12 SCENES — 1920x1080)
# ==============================================================================

def scene_01() -> Image.Image:
    img, draw = make_base_frame(1, 12, "Bức tranh toàn cảnh đồ án — Bắt đầu từ con số 0")
    # Hero banner
    draw_round_box(draw, (60, 145, 1860, 395), fill=C_NAVY, outline=None, radius=24)
    draw_text_block(
        draw, 100, 175, 1720,
        "HƯỚNG DẪN TOÀN TẬP ĐỒ ÁN HỌC MÁY — NHÓM 14 (ICTU)",
        font(26, bold=True), (150, 215, 255), align="center",
    )
    draw_text_block(
        draw, 100, 225, 1720,
        "Nghiên cứu mô hình đối khớp sản phẩm đa phương thức\nthích nghi với nhiễu dữ liệu trong thương mại điện tử (NAM-PM)",
        font(40, bold=True), C_WHITE, line_gap=12, align="center",
    )

    # 4 roadmap blocks
    blocks = [
        ("PHẦN 1 (2 phút)", "LaTeX & Bản đồ thư mục", ["Hiểu LaTeX là gì trong 60 giây", "Biết chính xác từng file để nộp & sửa", "Cách dùng Overleaf không cần cài đặt"], C_BLUE, C_BLUE_BG),
        ("PHẦN 2 (3 phút)", "Hiểu bản chất AI NAM-PM", ["Bài toán thật trên Shopee / Lazada", "12 tín hiệu + trọng tài QCA-Gate", "Chống nhiễu ảnh, chữ và nhãn sai"], C_GREEN, C_GREEN_BG),
        ("PHẦN 3 (2 phút)", "Đọc kết quả & Chạy Demo", ["Đọc hiểu 4 biểu đồ quan trọng nhất", "Kết quả thật trên Lazada Việt Nam", "4 cú click chạy Web Demo ghi điểm"], C_GOLD, C_GOLD_BG),
        ("PHẦN 4 (2 phút)", "Học gì & Nói gì khi thi?", ["Lộ trình tự học gọn nhẹ trong 3 ngày", "Từ điển 6 thuật ngữ Học máy bình dân", "Cách trả lời câu hỏi khó của thầy"], C_RED, C_RED_BG),
    ]
    for i, (tag, hd, pts, acc, bg) in enumerate(blocks):
        bx = 60 + i * 458
        draw_card(draw, bx, 435, 426, 440, f"{tag}\n{hd}", pts, acc, bg, title_sz=26, body_sz=23)
    return img


def scene_02() -> Image.Image:
    img, draw = make_base_frame(2, 12, "LaTeX là gì? Hiểu siêu dễ trong 60 giây")
    draw_card(
        draw, 60, 145, 560, 430,
        "Microsoft Word (Cách quen thuộc)",
        [
            "Vừa gõ chữ vừa tự căn lề, chỉnh font bằng tay",
            "Báo cáo dài 50 trang rất dễ nhảy hình, lệch bảng",
            "Đánh số công thức toán và 36 trích dẫn dễ nhầm",
            "Gõ sao thấy vậy (WYSIWYG)",
        ],
        C_GOLD, C_GOLD_BG, title_sz=28, body_sz=24,
    )
    draw_card(
        draw, 660, 145, 1200, 430,
        "LaTeX (Chuẩn báo cáo khoa học Khoa CNTT – ICTU)",
        [
            "Giống như 'viết code tạo sách': bạn chỉ gõ nội dung chữ vào file đuôi .tex",
            "File main.tex ghép các chương (chapter1..5.tex) + danh sách trích dẫn (references.bib)",
            "Nhấn nút Biên dịch (XeLaTeX) → Máy tự động căn lề, làm Mục lục, đánh số Hình/Bảng, xếp chuẩn 36 tài liệu IEEE và xuất ra file main.pdf đẹp như sách in!",
            "Nhóm đã viết & biên dịch sẵn 100% → Bạn đã có sẵn file report_latex/main.pdf (50 trang)!",
        ],
        C_BLUE, C_BLUE_BG, title_sz=28, body_sz=24,
    )

    # Bottom 3 steps to edit on Overleaf
    draw_round_box(draw, (60, 610, 1860, 880), fill=C_WHITE, outline=C_GREEN, width=3, radius=20)
    draw.text((95, 632), "KHI THẦY BẢO SỬA MỘT CÂU TRONG BÁO CÁO LATEX — LÀM ĐÚNG 3 BƯỚC TRÊN OVERLEAF:", font=font(26, bold=True), fill=C_GREEN)
    steps = [
        ("Bước 1: Lên Overleaf.com", "Đăng nhập miễn phí → bấm New Project → Upload Project → chọn file Nhom14_BaoCao_LaTeX_Overleaf.zip"),
        ("Bước 2: Chọn Compiler = XeLaTeX", "Bấm nút Menu (góc trái trên) → đổi mục Compiler từ pdfLaTeX sang XeLaTeX (để gõ tiếng Việt đẹp)"),
        ("Bước 3: Sửa chữ & tải PDF", "Mở chapters/chapter1.tex (hoặc chương cần sửa) → sửa chữ tiếng Việt như Notepad → bấm Recompile → Download PDF"),
    ]
    for i, (st, sb) in enumerate(steps):
        sx = 90 + i * 590
        draw_round_box(draw, (sx, 690, sx + 555, 855), fill=C_GREEN_BG, outline=C_GREEN, width=2, radius=14)
        draw.text((sx + 20, 705), st, font=font(23, bold=True), fill=C_NAVY)
        draw_text_block(draw, sx + 20, 745, 515, sb, font(20), C_DARK, line_gap=6)
    return img


def scene_03() -> Image.Image:
    img, draw = make_base_frame(3, 12, "Bản đồ thư mục dự án — File nào dùng để làm gì?")
    cards = [
        ("1. BỘ NỘP BÀI & BÁO CÁO", [
            "report_latex/main.pdf → Báo cáo chuẩn ICTU (50 trang, 36 trích dẫn IEEE)",
            "Nhom14_BaoCao_LaTeX_Overleaf.zip → Tải thẳng lên Overleaf nếu cần sửa",
            "report/Bao_cao_Duyet_Tien_Do_Nhom14.docx → Báo cáo duyệt tiến độ 5 GĐ",
        ], C_BLUE, C_BLUE_BG),
        ("2. BỘ THUYẾT TRÌNH & PHẢN BIỆN", [
            "presentation/ThuyetTrinh_Nhom14_NAM_PM.pptx → 17 Slide chuẩn ICTU (ít chữ)",
            "presentation/Kich_ban_Thuyet_trinh_va_QA.docx → Phân vai 4 bạn + 10 câu Q&A",
            "Mỗi slide đều có sẵn Speaker Notes (ghi chú lời nói ở bên dưới PowerPoint)",
        ], C_GREEN, C_GREEN_BG),
        ("3. MÃ NGUỒN AI & DỮ LIỆU THẬT", [
            "src/ → Toàn bộ code Python AI (models.py, noise_engine.py, demo_app.py...)",
            "data/ → Tập Amazon ABO (25.860 cặp) + Lazada Việt Nam 2024 (400 cặp & 532 ảnh)",
            "checkpoints/ → Trọng số 'bộ não AI' đã huấn luyện xong (không phải train lại!)",
        ], C_GOLD, C_GOLD_BG),
        ("4. CHẠY DEMO & GỬI NHÓM", [
            "Mo_Demo_Nhom14.bat → NHẤP ĐÚP file này là tự mở Web Demo Shopee/Lazada!",
            "Nhom14_TronBo_NopBai_Demo_Data_LaTeX_Slide.zip → 1 file ZIP gộp TẤT CẢ (53 MB)",
            "HUONG_DAN_NHOM_14.txt → Tờ hướng dẫn nhanh để gửi cho 3 bạn cùng nhóm",
        ], C_RED, C_RED_BG),
    ]
    positions = [(60, 145), (980, 145), (60, 525), (980, 525)]
    for (title, pts, acc, bg), (x, y) in zip(cards, positions):
        draw_card(draw, x, y, 880, 350, title, pts, acc, bg, title_sz=27, body_sz=23)
    return img


def scene_04() -> Image.Image:
    img, draw = make_base_frame(4, 12, "Bài toán thực tế: AI giải quyết chuyện gì trên Shopee / Lazada?")
    paste_fit(img, FIGURES_DIR / "fig2_noise_examples.png", 60, 138, 1800, 440, border=C_BLUE)

    tags = [
        ("1. NHIỄU HÌNH ẢNH", "Dán banner FLASH SALE, FREESHIP đè lên ảnh; ảnh mờ, che khuất hoặc mất ảnh", C_GOLD, C_GOLD_BG),
        ("2. NHIỄU VĂN BẢN", "Nhồi từ khóa SEO ('giá rẻ, xả kho, hỏa tốc'), sai chính tả, cắt tên hãng, trống chữ", C_BLUE, C_BLUE_BG),
        ("3. LỆCH PHA ẢNH–CHỮ", "Khi 1 kênh bị hỏng, hình ảnh và tiêu đề trong cùng tin đăng mất liên kết ngữ nghĩa", C_GREEN, C_GREEN_BG),
        ("4. NHIỄU NHÃN (10–30%)", "Dữ liệu lớn gán nhãn bán tự động nên 10%–30% cặp lúc học bị gán NHẦM nhãn", C_RED, C_RED_BG),
    ]
    for i, (t, b, acc, bg) in enumerate(tags):
        tx = 60 + i * 458
        draw_card(draw, tx, 602, 426, 275, t, [b], acc, bg, title_sz=24, body_sz=22)
    return img


def scene_05() -> Image.Image:
    img, draw = make_base_frame(5, 12, "Tại sao các mô hình AI thông thường bị 'ngã ngựa'?")
    draw_round_box(draw, (60, 145, 1860, 265), fill=C_NAVY, radius=18)
    draw_text_block(
        draw, 90, 168, 1740,
        "Hãy tưởng tượng việc chấm 2 sản phẩm có giống nhau không giống như nhờ 2 VỊ GIÁM KHẢO:\n"
        "Ông GIÁM KHẢO ẢNH (nhìn hình)  và  Ông GIÁM KHẢO CHỮ (đọc tiêu đề)",
        font(27, bold=True), C_WHITE, line_gap=8, align="center",
    )

    cols = [
        ("CÁCH 1: ĐƠN PHƯƠNG THỨC", [
            "Chỉ dùng 1 ông giám khảo (chỉ nhìn ảnh hoặc chỉ đọc chữ)",
            "Hễ shop đăng mất ảnh hoặc bỏ trống tiêu đề → AI 'mù' hoàn toàn!",
            "Kết quả thực tế: Text-Only tụt còn 0,76; Image-Only chỉ 0,73 khi nhiễu 50%",
        ], C_GOLD, C_GOLD_BG),
        ("CÁCH 2: GHÉP NỐI TĨNH (Naive)", [
            "Dùng cả 2 ông nhưng LUÔN chia trọng số CỨNG (không biết ai đang bị nhiễu)",
            "Ông Chữ bị spam SEO làm loạn, máy vẫn cố nghe theo → kéo sai kết quả chung!",
            "Kết quả thực tế: Spam SEO làm Naive Fusion tụt thảm xuống F1 = 0,5922!",
        ], C_RED, C_RED_BG),
        ("CÁCH 3: HÀM LỖI BCE CHUẨN", [
            "Khi tập huấn luyện có 30% nhãn gán sai, mạng sâu cố ép sai số về 0",
            "Mạng học thuộc lòng luôn cả những cặp gán sai (hiện tượng Memorization)",
            "Hậu quả: Ra thực tế gặp sản phẩm mới sẽ đoán sai hàng loạt!",
        ], C_BLUE, C_BLUE_BG),
    ]
    for i, (t, pts, acc, bg) in enumerate(cols):
        draw_card(draw, 60 + i * 612, 300, 576, 575, t, pts, acc, bg, title_sz=27, body_sz=24)
    return img


def scene_06() -> Image.Image:
    img, draw = make_base_frame(6, 12, "Trái tim đồ án: Kiến trúc NAM-PM hoạt động ra sao?")
    paste_fit(img, FIGURES_DIR / "nampm_architecture.png", 60, 138, 1180, 745, border=C_BLUE)

    steps = [
        ("1. CLIP (Cùng 1 ngôn ngữ)", "Biến Ảnh & Chữ (Anh/Việt) thành vector 512 số chung 1 không gian", C_BLUE, C_BLUE_BG),
        ("2. 12 Tín hiệu khám sức khỏe", "Tự soi ảnh mờ, viền banner 18%, ảnh trắng & chữ spam SEO (không cần nhãn)", C_GOLD, C_GOLD_BG),
        ("3. Trọng tài QCA-Gate + Bridge", "Tự chia điểm tin cậy g_img + g_txt = 100% và đối chiếu chéo Ảnh ↔ Chữ", C_GREEN, C_GREEN_BG),
        ("4. Huấn luyện NAM-Loss", "Tập chịu nhiễu (28% ảnh + 28% chữ) & tự hạ trọng số mẫu nghi gán sai nhãn", C_RED, C_RED_BG),
    ]
    for i, (t, b, acc, bg) in enumerate(steps):
        draw_card(draw, 1270, 138 + i * 190, 590, 172, t, [b], acc, bg, title_sz=23, body_sz=20)
    return img


def scene_07() -> Image.Image:
    img, draw = make_base_frame(7, 12, "Dữ liệu thật (0% rò rỉ) & Dây chuyền 5 file Code Python")
    paste_fit(img, FIGURES_DIR / "fig1_eda_dataset.png", 60, 140, 1020, 480, border=C_BLUE)

    draw_card(
        draw, 1110, 140, 750, 480,
        "Điểm 'ăn tiền' về Dữ liệu sạch",
        [
            "Amazon ABO: 25.860 cặp (16.000 Train · 2.048 Val · 7.812 Test) thuộc 222 ngành hàng",
            "Kiểm toán chống rò rỉ: Tự phát hiện & XÓA 33 sản phẩm trùng giữa đề ôn (Train) và đề thi (Test) → 0% rò rỉ!",
            "Lazada Việt Nam 2024: 200 sản phẩm thật (400 cặp, 5 ngành hàng) để thử tiếng Việt",
            "Chạy trên GPU RTX 4050: Trích đặc trưng & train 8 mô hình mất ~4 phút!",
        ],
        C_GREEN, C_GREEN_BG, title_sz=28, body_sz=23,
    )

    # Bottom 5-file code pipeline
    files = [
        ("1. data_prep.py", "Tải ABO, xóa 33 mã trùng,\nchia Train / Val / Test"),
        ("2. noise_engine.py", "Tạo 4 loại nhiễu thật &\nđo 12 tín hiệu chất lượng"),
        ("3. feature_extractor.py", "Chạy CLIP trên GPU RTX 4050\nlưu cache vector 512D"),
        ("4. models + train_and_eval", "Huấn luyện 8 mô hình &\nchạy Stress-Test 0%–50%"),
        ("5. eval_vn + demo_app", "Thử Lazada VN 2024 &\nmở Web Demo Gradio"),
    ]
    for i, (fn, desc) in enumerate(files):
        fx = 60 + i * 366
        draw_round_box(draw, (fx, 650, fx + 336, 875), fill=C_WHITE, outline=C_NAVY, width=2, radius=16)
        draw_pill(draw, fx + 12, 664, 312, 48, fn, fill=C_NAVY, fg=C_WHITE, sz=20)
        draw_text_block(draw, fx + 18, 732, 300, desc, font(20), C_DARK, line_gap=8, align="center")
        if i < 4:
            draw.text((fx + 340, 742), "→", font=font(34, bold=True), fill=C_GREEN)
    return img


def scene_08() -> Image.Image:
    img, draw = make_base_frame(8, 12, "Cách đọc 2 biểu đồ kết quả QUAN TRỌNG NHẤT khi thuyết trình")
    paste_fit(img, FIGURES_DIR / "fig4_input_noise_curves.png", 60, 140, 910, 485, border=C_BLUE)
    paste_fit(img, FIGURES_DIR / "fig5_adaptive_gate_behavior.png", 995, 140, 865, 485, border=C_GREEN)

    draw_kpi(draw, 60, 655, 426, 225, "0,9643", "F1 tập sạch ABO\n(ROC-AUC 0,9926)", C_BLUE, C_BLUE_BG, val_sz=48)
    draw_kpi(draw, 518, 655, 426, 225, "+6,23%", "Hơn Naive ở 50% nhiễu\n(0,9458 vs 0,8835)", C_GREEN, C_GREEN_BG, val_sz=48)
    draw_kpi(draw, 976, 655, 426, 225, "+30,02%", "Chống Spam SEO!\n(0,8925 vs Naive 0,5922)", C_GOLD, C_GOLD_BG, val_sz=48)
    draw_kpi(draw, 1434, 655, 426, 225, "17% ↔ 92%", "QCA-Gate tự đổi trọng số\nẢnh khi Banner / Mất chữ", C_RED, C_RED_BG, val_sz=44)
    return img


def scene_09() -> Image.Image:
    img, draw = make_base_frame(9, 12, "Chống 30% nhiễu nhãn & Kết quả thật trên Lazada Việt Nam 2024")
    paste_fit(img, FIGURES_DIR / "fig6_label_noise_robustness.png", 60, 140, 880, 500, border=C_BLUE)
    paste_fit(img, FIGURES_DIR / "fig9_vn_lazada_zeroshot.png", 965, 140, 895, 500, border=C_GREEN)

    draw_card(
        draw, 60, 665, 880, 215,
        "Thử thách 1: Cố tình đảo sai 30% nhãn lúc học",
        [
            "Naive BCE bị ghi nhớ nhãn sai → tụt xuống F1 = 0,8886",
            "NAM-PM (SCE + Warmup) giữ vững F1 = 0,9233 (+3,47%)",
        ],
        C_BLUE, C_BLUE_BG, title_sz=25, body_sz=22,
    )
    draw_card(
        draw, 965, 665, 895, 215,
        "Thử thách 2: Zero-Shot trên 200 SP thật Lazada VN 2024",
        [
            "Naive Fusion sụp đổ hoàn toàn (ROC-AUC chỉ 0,42–0,49 như đoán bừa)",
            "NAM-PM giữ ROC-AUC = 0,91 (tới 0,95 khi mất ảnh), Spam SEO +10,72% F1!",
        ],
        C_GREEN, C_GREEN_BG, title_sz=25, body_sz=22,
    )
    return img


def scene_10() -> Image.Image:
    img, draw = make_base_frame(10, 12, "Hướng dẫn từng bước chạy Web Demo Shopee / Lazada ghi điểm")
    paste_fit(img, FIGURES_DIR / "demo_ui_screenshot.png", 60, 145, 1140, 730, border=C_NAVY)

    steps = [
        ("Bước 1: Khởi chạy 1 chạm", "Nhấp đúp file Mo_Demo_Nhom14.bat → chờ 5 giây → mở http://127.0.0.1:7860", C_BLUE, C_BLUE_BG),
        ("Bước 2: Chọn Chảo SUNHOUSE + Banner", "Bấm mẫu 1 Lazada VN → chọn Ảnh B = Banner KM → bấm Chạy → NAM-PM vẫn báo KHỚP 99,9%!", C_GREEN, C_GREEN_BG),
        ("Bước 3: Cho thầy thấy QCA-Gate tự nhảy!", "Đổi Ảnh B = Mất ảnh → thanh Ảnh tụt mạnh, Chữ vọt lên! Đổi sang Spam SEO → thanh Ảnh lại vọt lên!", C_GOLD, C_GOLD_BG),
        ("Bước 4: Khoe Tab 2 & Tab 3", "Mở Tab 2 (9 biểu đồ 300 DPI + tải Báo cáo) và Tab 3 (Góp ý của cả 4 thành viên Nhóm 14)", C_RED, C_RED_BG),
    ]
    for i, (t, b, acc, bg) in enumerate(steps):
        draw_card(draw, 1230, 145 + i * 186, 630, 168, t, [b], acc, bg, title_sz=23, body_sz=20)
    return img


def scene_11() -> Image.Image:
    img, draw = make_base_frame(11, 12, "Bạn cần học gì trong 3 ngày để hiểu sâu & tự tin bảo vệ?")
    # Left: 3-day roadmap
    days = [
        ("NGÀY 1 (2 giờ) — Nắm 6 từ khóa cốt lõi", [
            "Đọc kỹ bảng 6 khái niệm bên phải & xem lại Phần 4–6 của video này",
            "Nắm chắc 5 con số vàng: 0,9643 · +6,23% · +30,02% · 0,9233 · AUC 0,91",
        ], C_BLUE, C_BLUE_BG),
        ("NGÀY 2 (2 giờ) — Tập nói Slide & bấm Demo", [
            "Mở ThuyetTrinh_Nhom14_NAM_PM.pptx → đọc phần Notes dưới mỗi slide",
            "Tập bấm thử Demo Mo_Demo_Nhom14.bat đủ 3 kịch bản (Banner, Mất ảnh, Spam)",
        ], C_GREEN, C_GREEN_BG),
        ("NGÀY 3 (1 giờ) — Thuộc 5 câu phản biện 'tủ'", [
            "Mở Kich_ban_Thuyet_trinh_va_QA.docx → học 5 câu thầy hay hỏi nhất:",
            "TF-IDF 0,99 · Naive+NoiseAug · 33 mã trùng · Combo 3 chai · Tốc độ 0,007 ms",
        ], C_GOLD, C_GOLD_BG),
    ]
    for i, (t, pts, acc, bg) in enumerate(days):
        draw_card(draw, 60, 145 + i * 250, 920, 228, t, pts, acc, bg, title_sz=26, body_sz=22)

    # Right: 6-term pocket glossary
    draw_card(
        draw, 1010, 145, 850, 728,
        "TỪ ĐIỂN BỎ TÚI 6 THUẬT NGỮ HỌC MÁY (BÌNH DÂN)",
        [
            "Embedding (Vector đặc trưng): Chuyển ảnh/chữ thành dãy 512 con số để máy tính đo độ giống nhau",
            "F1-score (0 → 1): Điểm cân bằng giữa 'đoán đúng' và 'không bỏ sót' (càng gần 1 càng tốt)",
            "ROC-AUC (0,5 → 1): Khả năng phân tách sản phẩm khớp vs khác (0,5 = đoán bừa; >0,9 = xuất sắc)",
            "Data Leakage (Rò rỉ dữ liệu): Đề thi bị lẫn vào đề ôn — nhóm đã loại 33 mã trùng để đạt 0%",
            "Ablation Study (Cắt bỏ): Tắt từng linh kiện của NAM-PM để chứng minh linh kiện nào cũng có ích",
            "Zero-Shot: Mang mô hình học tiếng Anh sang test thẳng tiếng Việt Lazada mà KHÔNG cần học lại!",
        ],
        C_NAVY, C_WHITE, title_sz=26, body_sz=22,
    )
    return img


def scene_12() -> Image.Image:
    img, draw = make_base_frame(12, 12, "Checklist ngày bảo vệ & 3 câu 'thần chú' ghi điểm với thầy")
    draw_card(
        draw, 60, 145, 890, 520,
        "CHECKLIST 5 VIỆC TRƯỚC GIỜ LÊN BẢO VỆ",
        [
            "1. Mở sẵn Mo_Demo_Nhom14.bat trước 5 phút (trình duyệt sẵn ở 127.0.0.1:7860)",
            "2. Mở sẵn 17 Slide (ThuyetTrinh_Nhom14_NAM_PM.pptx) ở chế độ Presenter View để nhìn Notes",
            "3. Chuẩn bị sẵn bản PDF báo cáo LaTeX 50 trang (main.pdf) & Báo cáo tiến độ 5 GĐ",
            "4. Thống nhất ai nói slide nào theo bảng phân công 4 thành viên (12–14 phút)",
            "5. Luôn giữ bình tĩnh: nói chậm, chỉ tay thẳng vào biểu đồ & thanh QCA-Gate!",
        ],
        C_BLUE, C_BLUE_BG, title_sz=27, body_sz=23,
    )
    draw_card(
        draw, 980, 145, 880, 520,
        "3 CÂU 'THẦN CHÚ' GHI ĐIỂM KHI THUYẾT TRÌNH",
        [
            "Mở bài: 'Thưa thầy, trên Shopee/Lazada ảnh bị dán banner, chữ bị spam SEO nên AI ghép tĩnh dễ sai — Nhóm 14 đề xuất NAM-PM tự biết tin kênh sạch!'",
            "Chốt kết quả: 'Ở 50% nhiễu hỗn hợp NAM-PM đạt 0,9458, spam SEO tăng tới +30,02% nhờ QCA-Gate tự dồn 71–92% sang ảnh!'",
            "Trung thực hạn chế: 'Nhóm cũng chỉ rõ ca lỗi combo 3 chai vs 1 chai và hướng kết hợp OCR + LoRA cho sàn Việt Nam!'",
        ],
        C_GREEN, C_GREEN_BG, title_sz=27, body_sz=23,
    )
    draw_round_box(draw, (60, 700, 1860, 875), fill=C_NAVY, radius=20)
    draw_text_block(
        draw, 100, 728, 1720,
        "CHÚC BẠN VÀ NHÓM 14 TỰ TIN THUYẾT TRÌNH & ĐẠT ĐIỂM CAO NHẤT MÔN HỌC MÁY!\n"
        "Đừng quên mở kèm tệp Huong_dan_Tu_A_den_Z_Cho_Nguoi_Moi.docx để vừa xem vừa ôn tập nhé.",
        font(30, bold=True), C_WHITE, line_gap=14, align="center",
    )
    return img


# ==============================================================================
# NARRATION SCRIPT (12 SCENES × 3-4 NATURAL VIETNAMESE SEGMENTS = 42 SEGMENTS)
# Each segment generates an individual TTS MP3 + synced subtitle frame!
# ==============================================================================

SCENES: List[Tuple[Callable[[], Image.Image], List[str]]] = [
    (scene_01, [
        "Xin chào bạn! Nếu hiện tại bạn đang nhìn vào đống thư mục code, file LaTeX, biểu đồ mà cảm thấy hơi choáng và chưa biết bắt đầu từ đâu, thì đừng lo lắng chút nào.",
        "Video này sẽ giải thích chậm rãi, cực kỳ dễ hiểu từ con số 0 mọi thứ về đồ án Học máy của Nhóm 14: LaTeX là gì, từng file trong máy dùng để làm gì, mô hình AI hoạt động như thế nào, và bạn cần học gì trong 3 ngày để lên thuyết trình tự tin trước thầy Trần Quang Quý.",
        "Bạn chỉ cần ngồi nghe hết 8 phút video này một lần, mọi mảnh ghép trong đầu bạn sẽ khớp lại ngay lập tức!",
    ]),
    (scene_02, [
        "Đầu tiên, câu hỏi cơ bản nhất: LaTeX là gì mà trường yêu cầu nộp báo cáo theo mẫu này? Bạn hãy so sánh nó với Microsoft Word cho dễ hình dung.",
        "Khi dùng Word, bạn vừa gõ chữ vừa phải tự kéo lề, chỉnh cỡ chữ, căn lại hình ảnh. Với báo cáo khoa học 50 trang có nhiều công thức toán và 36 tài liệu trích dẫn, dùng Word rất dễ bị nhảy trang hoặc sai số thứ tự.",
        "Còn LaTeX giống như cách viết code để máy tự in sách. Bạn chỉ cần gõ nội dung vào các file chữ đuôi chấm tex, liệt kê tài liệu tham khảo vào file references chấm bib, rồi bấm nút biên dịch. Máy sẽ tự động làm bìa chuẩn ICTU, tự tạo mục lục, đánh số hình bảng, vẽ công thức toán siêu đẹp và xuất ra file main chấm pdf.",
        "Tin vui là toàn bộ báo cáo 50 trang đã được biên dịch sẵn thành file main chấm pdf. Sau này nếu thầy bảo sửa một câu chữ nào đó, bạn không cần cài phần mềm phức tạp: chỉ cần vào trang web Overleaf chấm com, tải file Nhom14 BaoCao LaTeX Overleaf chấm zip lên, chọn trình biên dịch XeLaTeX, sửa chữ như Notepad rồi bấm nút tải PDF là xong!",
    ]),
    (scene_03, [
        "Tiếp theo, hãy cùng mở bản đồ thư mục dự án để bạn biết chính xác file nào dùng vào việc gì, tránh bị rối mắt.",
        "Nhóm thứ nhất là bộ nộp bài: trong thư mục report gạch dưới latex có file main chấm pdf dài 50 trang, đầy đủ 36 trích dẫn khoa học chuẩn IEEE. Trong thư mục report có bản Word báo cáo duyệt tiến độ 5 giai đoạn.",
        "Nhóm thứ hai là bộ thuyết trình: nằm gọn trong thư mục presentation gồm file PowerPoint 17 slide chuẩn phông ICTU đã tối giản chữ, và file kịch bản chia vai cho 4 thành viên kèm 10 câu hỏi phản biện.",
        "Nhóm thứ ba là phần não AI: thư mục src chứa toàn bộ code Python, thư mục data chứa dữ liệu thật từ Amazon và Lazada Việt Nam, còn checkpoints chứa bộ não AI đã huấn luyện sẵn. Cuối cùng, muốn chạy Demo bạn chỉ cần nhấp đúp duy nhất file Mo gạch dưới Demo gạch dưới Nhom14 chấm bat!",
    ]),
    (scene_04, [
        "Bây giờ ta bước vào phần quan trọng nhất: Đồ án này thật ra đang giải bài toán gì? Hãy lấy ví dụ ngay trên Shopee và Lazada mà ngày nào bạn cũng thấy.",
        "Cùng một chiếc chảo chống dính SUNHOUSE, có hàng chục shop cùng đăng bán. Nhưng shop A chụp ảnh sạch, còn shop B lại dán khung đỏ FLASH SALE, FREESHIP XTRA đè lên ảnh, hoặc ảnh bị mờ, thậm chí lỗi mất ảnh.",
        "Tiêu đề cũng vậy: người bán nhồi nhét hàng loạt từ khóa SEO như xả kho, giá rẻ, hỏa tốc, sai chính tả hoặc bỏ trống. Chưa hết, dữ liệu gán nhãn tự động trên sàn thường có từ 10 đến 30 phần trăm bị gán sai nhãn lúc huấn luyện.",
        "Nhiệm vụ của mô hình AI trong đồ án này là nhìn vào hai tin đăng gồm ảnh và tiêu đề, rồi phán đoán chính xác hai tin đó có phải CÙNG MỘT SẢN PHẨM hay không, ngay cả khi dữ liệu chứa đầy 4 loại nhiễu kể trên!",
    ]),
    (scene_05, [
        "Vậy tại sao các mô hình AI thông thường lại thất bại trước dữ liệu Shopee, Lazada? Bạn hãy tưởng tượng việc chấm hai sản phẩm giống như nhờ hai vị giám khảo: Ông Giám khảo Ảnh và Ông Giám khảo Chữ.",
        "Cách làm thứ nhất là đơn phương thức, tức chỉ thuê đúng một ông giám khảo. Nếu chỉ dùng ảnh mà shop đăng ảnh lỗi, hoặc chỉ đọc chữ mà tiêu đề bị trống, thì hệ thống bị mù ngay lập tức.",
        "Cách làm thứ hai là ghép nối tĩnh, gọi là Naive Fusion. Nó dùng cả hai giám khảo nhưng luôn chia điểm theo tỷ lệ cố định. Khi ông Chữ bị spam SEO làm loạn, máy vẫn cố nghe theo ông Chữ, kéo sai luôn kết quả cuối cùng xuống chỉ còn 0 phẩy 59 điểm F1.",
        "Còn cách huấn luyện thông thường bằng hàm lỗi BCE khi gặp 30 phần trăm nhãn bị gán sai thì mạng nơ-ron sâu sẽ học thuộc lòng luôn cả những cái sai đó. Vì vậy ta mới cần một kiến trúc biết tự thích nghi với nhiễu!",
    ]),
    (scene_06, [
        "Đây chính là trái tim của đồ án: mô hình NAM-PM do Nhóm 14 đề xuất. Bạn chỉ cần nhớ đúng 4 bước cực kỳ logic trên sơ đồ này.",
        "Bước 1, dùng bộ mã hóa CLIP để biến cả hình ảnh và tiêu đề tiếng Anh hoặc tiếng Việt về chung một ngôn ngữ toán học gồm 512 con số. Vì ở chung không gian nên máy vừa so được ảnh với ảnh, chữ với chữ, lại vừa so chéo được ảnh bên này với chữ bên kia.",
        "Bước 2, trước khi chấm điểm, máy tự khám sức khỏe đầu vào bằng 12 tín hiệu chất lượng không cần nhãn: soi xem ảnh có mờ không bằng toán tử Laplacian, viền ảnh 18 phần trăm có màu sặc sỡ kiểu banner khuyến mãi không, ảnh có trắng trơn không, và tiêu đề có nhồi từ khóa spam SEO không.",
        "Bước 3 là điểm sáng giá nhất: Bộ cổng QCA-Gate đóng vai trọng tài thông minh, tự chia điểm tin cậy giữa ảnh và chữ sao cho tổng bằng 100 phần trăm. Kênh nào bẩn thì tự hạ điểm, kênh nào sạch thì tăng điểm, kèm nhánh cầu nối chéo Cross-Modal Bridge để cứu những ca bị mất tiêu đề. Cuối cùng ở bước 4, lúc huấn luyện ta cho máy tập làm quen với nhiễu và dùng hàm lỗi NAM-Loss để tự hạ trọng số những mẫu nghi bị gán sai nhãn.",
    ]),
    (scene_07, [
        "Tiếp theo là phần dữ liệu và dây chuyền code Python. Đây là chi tiết rất dễ ghi điểm khoa học khi thầy hỏi.",
        "Nhóm dùng bộ dữ liệu thương mại điện tử thật Amazon Berkeley Objects với 25 nghìn 860 cặp sản phẩm để huấn luyện và kiểm thử. Đặc biệt, khi kiểm toán dữ liệu gốc bằng file data prep, nhóm phát hiện có 33 sản phẩm bị trùng lặp giữa tập học và tập thi ban đầu, nên đã loại bỏ sạch để bảo đảm 0 phần trăm rò rỉ dữ liệu.",
        "Ngoài ra, nhóm còn thu thập 200 sản phẩm tiếng Việt thật thuộc 5 ngành hàng từ Lazada Việt Nam 2024 tạo thành 400 cặp kiểm thử thực tế.",
        "Còn về code trong thư mục src, bạn chỉ cần nhớ 5 bước nối tiếp nhau: data prep làm sạch dữ liệu, noise engine tạo nhiễu và đo 12 tín hiệu, feature extractor chạy CLIP trên GPU RTX 4050, models và train and eval huấn luyện so sánh 8 mô hình, và cuối cùng demo app mở giao diện web cho bạn trình diễn!",
    ]),
    (scene_08, [
        "Khi lên thuyết trình, bạn sẽ đứng trước 2 biểu đồ quan trọng nhất này. Mình chỉ bạn cách đọc và nói thật tự tin trong 30 giây.",
        "Ở biểu đồ bên trái, đường màu xanh lá đậm ở trên cùng chính là mô hình NAM-PM của nhóm. Khi tỷ lệ nhiễu tăng dần từ 0 đến 50 phần trăm, các mô hình khác đều cắm đầu đi xuống, còn đường xanh của nhóm gần như đi ngang, giữ vững 0 phẩy 9458 điểm F1 ở 50 phần trăm nhiễu hỗn hợp, cao hơn ghép nối tĩnh tới 6 phẩy 23 phần trăm.",
        "Còn biểu đồ bên phải là bằng chứng đắt giá nhất chứng minh mô hình thực sự biết thích nghi. Bạn chỉ thẳng vào các cột màu cam bên dưới: khi ảnh bị dán banner khuyến mãi hoặc mất ảnh, trọng tài QCA-Gate lập tức hạ niềm tin vào ảnh xuống chỉ còn 17 phần trăm và dồn 83 phần trăm sang văn bản.",
        "Ngược lại, khi tiêu đề bị nhồi từ khóa spam SEO hoặc mất hẳn chữ, trọng số ảnh tự động vọt lên từ 71 đến gần 92 phần trăm, giúp điểm F1 cao hơn mô hình ghép nối tĩnh tới hơn 30 phần trăm!",
    ]),
    (scene_09, [
        "Không chỉ chống nhiễu đầu vào, đồ án còn có hai kết quả cực mạnh để thuyết phục giảng viên.",
        "Thứ nhất ở biểu đồ bên trái: khi nhóm cố tình đảo sai tới 30 phần trăm nhãn trong tập huấn luyện, mô hình dùng hàm lỗi BCE thông thường bị tụt xuống 0 phẩy 8886, còn NAM-PM nhờ hàm lỗi SCE và cơ chế hạ trọng số sau Warmup vẫn giữ vững 0 phẩy 9233 điểm F1.",
        "Thứ hai ở biểu đồ bên phải là bài kiểm tra thực tế tại Việt Nam: mang mô hình đã học tiếng Anh sang chạy thẳng Zero-Shot không cần học lại trên 200 sản phẩm thật từ Lazada Việt Nam 2024.",
        "Kết quả rất ấn tượng: mô hình Naive Fusion bị sụp đổ hoàn toàn với điểm ROC-AUC chỉ 0 phẩy 45 ngang tung đồng xu, trong khi NAM-PM vẫn giữ ROC-AUC đạt 0 phẩy 91, tăng hơn 10 phẩy 7 phần trăm điểm F1 khi gặp spam SEO tiếng Việt, và cổng QCA-Gate vẫn chuyển trọng số cực chuẩn!",
    ]),
    (scene_10, [
        "Bây giờ là phần giúp bạn ghi điểm tuyệt đối trong mắt thầy: chạy Web Demo trực tiếp trong 2 phút. Thao tác cực kỳ đơn giản gồm 4 bước.",
        "Bước 1, trước giờ bảo vệ 5 phút, bạn nhấp đúp file Mo Demo Nhom14 chấm bat và mở sẵn trình duyệt tại địa chỉ 127 chấm 0 chấm 0 chấm 1 cổng 7860.",
        "Bước 2, ở Tab 1 bạn bấm chọn mẫu số 1 là chiếc Chảo chống dính SUNHOUSE từ Lazada Việt Nam, chọn mô phỏng nhiễu ảnh B là Banner khuyến mãi Shopee LazMall rồi bấm nút chạy. Bạn chỉ cho thầy thấy dù ảnh bị phủ banner đỏ vàng chói mắt, NAM-PM vẫn dự đoán chính xác KHỚP 99 phẩy 9 phần trăm.",
        "Bước 3 là cú chốt hạ: bạn đổi nhiễu ảnh B sang Mất ảnh hoàn toàn rồi bấm chạy lại để thầy thấy thanh trọng số nhánh Ảnh tụt sâu xuống và nhánh Văn bản vọt lên. Sau đó đổi sang Spam SEO tiếng Việt thì hai thanh trọng số lập tức đảo chiều ngược lại! Cuối cùng mở nhanh Tab 2 xem 9 biểu đồ và Tab 3 xem khu vực góp ý nhóm.",
    ]),
    (scene_11, [
        "Vậy cụ thể từ hôm nay, bạn cần học những gì để hiểu thật sự chứ không phải học vẹt? Bạn chỉ cần đúng 3 ngày nhẹ nhàng, mỗi ngày 1 đến 2 tiếng.",
        "Ngày 1, bạn nắm vững 6 khái niệm cốt lõi bên phải màn hình: Embedding là cách biến ảnh chữ thành 512 con số; F1-score là điểm cân bằng độ chính xác và độ phủ; ROC-AUC đo khả năng tách cặp khớp và cặp khác; Data Leakage là lỗi lộ đề thi vào đề ôn; Ablation Study là thử tắt từng bộ phận xem bộ phận nào có ích; và Zero-Shot là test sang tiếng Việt mà không cần train lại.",
        "Ngày 2, bạn mở file PowerPoint 17 slide lên. Mình đã viết sẵn lời giảng chi tiết trong phần Speaker Notes ở dưới từng slide, bạn chỉ cần đọc qua 2 lượt và tự bấm chạy thử Web Demo 3 lần cho quen tay.",
        "Ngày 3, bạn mở file Kịch bản và Q&A, đọc kỹ 5 câu hỏi thầy hay hỏi nhất: vì sao TF-IDF đạt 0 phẩy 99 trên tập sạch, làm sao chứng minh thắng nhờ kiến trúc chứ không chỉ nhờ thêm dữ liệu nhiễu, chuyện loại bỏ 33 sản phẩm trùng, ca lỗi combo 3 chai dầu xả so với 1 chai lẻ, và tốc độ 0 phẩy 007 mili giây trên mỗi cặp.",
    ]),
    (scene_12, [
        "Cuối cùng là checklist 5 việc cần nhớ vào ngày bảo vệ: luôn mở sẵn file Demo và bộ 17 slide ở chế độ Presenter View trước 5 phút, mang theo file PDF 50 trang cùng báo cáo tiến độ 5 giai đoạn, và thống nhất rõ ai trình bày slide nào trong nhóm.",
        "Khi đứng nói trước thầy, đừng lo lắng nếu quên một vài chi tiết nhỏ. Hãy nói chậm rãi, tự nhiên, chỉ thẳng tay vào các cột màu cam của biểu đồ QCA-Gate và thẳng thắn thừa nhận hạn chế ở ca lỗi combo 3 chai so với 1 chai — giảng viên cực kỳ đánh giá cao sự trung thực và tư duy khoa học đó!",
        "Mình cũng đã tạo kèm một cuốn Sổ tay hướng dẫn từ A đến Z bằng file Word nằm ngay cạnh video này để bạn tiện in ra hoặc mở xem trên điện thoại. Chúc bạn và Nhóm 14 có một buổi bảo vệ thật tự tin và đạt điểm tuyệt đối môn Học máy!",
    ]),
]


def _clean_for_tts(text: str) -> str:
    """Normalize punctuation/acronyms for smooth, glitch-free Vietnamese TTS."""
    repl = [
        ("—", ", "),
        ("–", " đến "),
        ("NAM-PM", "Nam P M"),
        ("QCA-Gate", "Q C A Gate"),
        ("Cross-Modal Bridge", "Cross Modal Bridge"),
        ("F1-score", "điểm F1"),
        ("ROC-AUC", "ROC AUC"),
        ("LaTeX", "La Tếch"),
        ("XeLaTeX", "Xe La Tếch"),
        ("Overleaf", "Ô vơ líp"),
        ("PyTorch", "Pai Tót"),
        ("Gradio", "Gra đi ô"),
        ("CLIP", "Clip"),
        ("Zero-Shot", "Zero Shot"),
        ("Data Leakage", "rò rỉ dữ liệu Data Leakage"),
        ("Ablation Study", "nghiên cứu cắt bỏ Ablation"),
        ("Presenter View", "chế độ Presenter View"),
        ("Speaker Notes", "ghi chú Speaker Notes"),
    ]
    out = text
    for a, b in repl:
        out = out.replace(a, b)
    return out


def generate_all_tts(cache_dir: Path) -> List[Tuple[int, int, str, Path, float]]:
    """Generate consistent Vietnamese MP3 voiceover for every segment using gTTS with caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    records: List[Tuple[int, int, str, Path, float]] = []
    idx = 0
    for s_idx, (_, segs) in enumerate(SCENES):
        for seg_text in segs:
            mp3_path = cache_dir / f"seg_{idx:03d}.mp3"
            spoken = _clean_for_tts(seg_text)
            if not (mp3_path.exists() and mp3_path.stat().st_size > 2000):
                for attempt in range(4):
                    try:
                        tts = gTTS(text=spoken, lang="vi", slow=False)
                        tts.save(str(mp3_path))
                        if mp3_path.exists() and mp3_path.stat().st_size > 2000:
                            break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (attempt + 1))
                time.sleep(0.12)
            raw_dur = float(MP3(str(mp3_path)).info.length)
            dur = raw_dur / ATEMPO
            records.append((idx, s_idx, seg_text, mp3_path, dur))
            if (idx + 1) % 8 == 0 or idx == 0:
                print(f"  -> TTS progress: {idx + 1} segments ready...")
            idx += 1
    return records


def build_video() -> Tuple[Path, float]:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out_mp4 = OUT_DIR / "Giai_Thich_Toan_Bo_Do_An_Nhom14.mp4"
    tts_cache = Path(r"C:\Users\leant\.gemini\antigravity\brain\5a3efc7a-f263-4b80-9d2a-822499946f94\scratch\tts_cache_gtts_v1")

    with tempfile.TemporaryDirectory(prefix="nampm_vid_") as tmp_str:
        tmp_dir = Path(tmp_str)
        print("[Video] Generating Vietnamese voiceover (gTTS, uniform crisp tone)...")
        records = generate_all_tts(tts_cache)
        total_segs = len(records)
        total_dur = sum(r[4] for r in records)
        print(f"[Video] Generated {total_segs} voice segments | Total duration: {total_dur/60:.2f} min ({total_dur:.1f}s)")

        # Render the 12 base scene images once & save preview frames for visual QA
        print("[Video] Rendering 12 Full HD (1920x1080) scene visuals...")
        base_scenes = [fn() for fn, _ in SCENES]
        preview_dir = tts_cache.parent / "vid_frames"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for s_i, b_img in enumerate(base_scenes):
            sample_cap = SCENES[s_i][1][0]
            add_caption_and_progress(b_img, sample_cap, s_i * 3, total_segs).save(
                str(preview_dir / f"scene_{s_i+1:02d}.png"), format="PNG"
            )

        # Also save a few key preview PNGs into OUT_DIR for quick reference? Keep OUT_DIR clean!
        seg_mp4s: List[Path] = []
        concat_txt = tmp_dir / "concat.txt"

        print("[Video] Composing synced caption frames & encoding H.264 segments...")
        for idx, s_idx, seg_text, mp3_path, dur in records:
            frame_img = add_caption_and_progress(base_scenes[s_idx], seg_text, idx, total_segs)
            png_path = tmp_dir / f"frame_{idx:03d}.png"
            frame_img.save(str(png_path), format="PNG", optimize=True)

            # Add 0.35s natural pause padding after each segment (0.65s at scene boundaries)
            is_scene_end = (idx + 1 == total_segs) or (records[idx + 1][1] != s_idx)
            pad_s = 0.65 if is_scene_end else 0.28
            seg_dur = dur + pad_s

            seg_mp4 = tmp_dir / f"seg_{idx:03d}.mp4"
            # Encode single-frame image + audio with apad to exact seg_dur
            cmd = [
                ffmpeg_exe, "-y",
                "-loop", "1", "-framerate", "24", "-i", str(png_path),
                "-i", str(mp3_path),
                "-t", f"{seg_dur:.3f}",
                "-af", f"atempo={ATEMPO:.2f},apad=pad_dur={pad_s:.3f}",
                "-c:v", "libx264", "-tune", "stillimage", "-preset", "veryfast", "-crf", "22",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                "-shortest",
                str(seg_mp4),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"ffmpeg failed on segment {idx}:\n{res.stderr[-800:]}")
            seg_mp4s.append(seg_mp4)

        with open(concat_txt, "w", encoding="utf-8") as f:
            for p in seg_mp4s:
                safe_p = str(p).replace("\\", "/")
                f.write(f"file '{safe_p}'\n")

        print("[Video] Concatenating into final Full HD MP4...")
        cmd_concat = [
            ffmpeg_exe, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res2 = subprocess.run(cmd_concat, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res2.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed:\n{res2.stderr[-800:]}")

    final_dur = sum(r[4] + (0.65 if (i + 1 == len(records) or records[i + 1][1] != r[1]) else 0.28) for i, r in enumerate(records))
    return out_mp4, final_dur


def build_study_handbook() -> Tuple[Path, Path]:
    md = """# SỔ TAY HƯỚNG DẪN TỪ A ĐẾN Z CHO NGƯỜI MỚI BẮT ĐẦU
**Đồ án Học phần Học máy — Nhóm 14 (ICTU 2026) — GVHD: TS. Trần Quang Quý**  
**Đề tài:** Nghiên cứu mô hình đối khớp sản phẩm đa phương thức thích nghi với nhiễu dữ liệu trong thương mại điện tử (**NAM-PM**)

> Tài liệu này được viết dành riêng cho người bắt đầu từ **con số 0** — giải thích cặn kẽ từ những điều nhỏ nhất (LaTeX là gì, mở file nào, học những khái niệm nào, nói gì khi bảo vệ) để bạn xem song song với video `Giai_Thich_Toan_Bo_Do_An_Nhom14.mp4`.

---

## PHẦN 1: LATEX LÀ GÌ? (HIỂU TRONG 1 PHÚT)

- **Word** = bạn vừa gõ chữ vừa phải tự căn lề, chỉnh font, kéo hình, đánh số trang và gõ tay danh mục tài liệu tham khảo. Báo cáo dài 50 trang rất hay bị nhảy trang/lệch bảng.
- **LaTeX** = giống như **"viết code tạo sách"**. Bạn chỉ gõ nội dung chữ vào các tệp đuôi `.tex` (như `chapter1.tex` → `chapter5.tex`), còn danh mục trích dẫn để trong tệp `references.bib`. Khi bấm nút **Biên dịch (Compile)**, máy tính tự động:
  - Tạo trang bìa chuẩn Khoa CNTT – ICTU;
  - Tự tạo Mục lục, Danh mục hình ảnh, Danh mục bảng;
  - Tự đánh số công thức toán học và tự định dạng **36 tài liệu tham khảo chuẩn IEEE `[1]`–`[36]`**;
  - Xuất ra tệp **`report_latex/main.pdf`** (50 trang) sắc nét như sách in.

### Nếu giảng viên yêu cầu sửa một câu trong báo cáo LaTeX thì làm sao? (3 bước siêu dễ — không cần cài gì)
1. Mở trình duyệt vào **https://www.overleaf.com** (đăng nhập bằng Gmail miễn phí).
2. Bấm **New Project → Upload Project** → chọn tệp **`Nhom14_BaoCao_LaTeX_Overleaf.zip`** trong thư mục dự án.
3. Bấm **Menu** (góc trên bên trái) → đổi mục **Compiler** thành **`XeLaTeX`** (bắt buộc để hiển thị đúng tiếng Việt). Sau đó mở thư mục `chapters/` (ví dụ `chapter1.tex`), sửa câu chữ tiếng Việt như dùng Notepad → bấm nút xanh **Recompile** → bấm biểu tượng tải PDF về nộp!

---

## PHẦN 2: BẢN ĐỒ THƯ MỤC DỰ ÁN — FILE NÀO DÙNG LÀM GÌ?

| Thư mục / Tệp | Công dụng thực tế | Bạn cần làm gì với nó? |
| :--- | :--- | :--- |
| `report_latex/main.pdf` | Báo cáo học phần chuẩn Form ICTU (50 trang, 36 trích dẫn IEEE) | **In nộp / gửi file PDF cho thầy** |
| `Nhom14_BaoCao_LaTeX_Overleaf.zip` | Mã nguồn LaTeX đóng gói sẵn | Chỉ dùng khi cần sửa chữ trên Overleaf |
| `presentation/ThuyetTrinh_Nhom14_NAM_PM.pptx` | Bộ **17 Slide** chuẩn phông ICTU (ít chữ, nhiều biểu đồ) | **Chiếu khi thuyết trình** (nhớ xem Speaker Notes bên dưới mỗi slide!) |
| `presentation/Kich_ban_Thuyet_trinh_va_QA.docx` | Phân vai 4 thành viên + kịch bản Demo + 10 câu Q&A | **Đọc để tập nói & ôn trả lời phản biện** |
| `report/Bao_cao_Duyet_Tien_Do_Nhom14.docx` | Báo cáo duyệt tiến độ 5 giai đoạn | Nộp khi thầy kiểm tra/duyệt tiến độ |
| `Mo_Demo_Nhom14.bat` | Nút khởi chạy 1 chạm Web Demo | **Nhấp đúp chuột** trước giờ bảo vệ 5 phút để mở Web Demo Shopee/Lazada |
| `src/` | Toàn bộ mã nguồn Python của AI | Minh chứng kỹ thuật nếu thầy muốn xem code (`models.py`, `noise_engine.py`, `demo_app.py`) |
| `data/` | Tập dữ liệu thật Amazon ABO (25.860 cặp) & Lazada VN 2024 (400 cặp) | Minh chứng dữ liệu thật (có sẵn `mau_tap_huan_luyen_100dong.csv` mở bằng Excel xem được ngay) |
| `checkpoints/` | Trọng số "bộ não AI" đã huấn luyện sẵn | Demo tự nạp file này nên chạy tức thì, **không cần train lại** |
| `Nhom14_TronBo_NopBai_Demo_Data_LaTeX_Slide.zip` | 1 tệp ZIP duy nhất gộp TẤT CẢ (53,5 MB) | **Gửi lên nhóm Zalo / nộp hệ thống của trường** |

---

## PHẦN 3: HIỂU TRỌN BỘ BẢN CHẤT AI (NAM-PM) KHÔNG CẦN CÔNG THỨC PHỨC TẠP

### 1. Bài toán làm gì?
Đưa vào **2 tin đăng sản phẩm** (mỗi tin gồm 1 ảnh + 1 tiêu đề). AI trả lời: **2 tin đăng này có phải CÙNG 1 SẢN PHẨM không?** (ví dụ: 2 shop trên Shopee cùng bán chiếc *Chảo chống dính SUNHOUSE*).

### 2. Tại sao lại khó? (4 loại nhiễu TMĐT)
1. **Nhiễu ảnh:** Dán banner đỏ/vàng (*FLASH SALE, FREESHIP XTRA, LazMall*), ảnh mờ, che khuất, hoặc mất ảnh.
2. **Nhiễu chữ:** Nhồi từ khóa SEO (*giá rẻ, xả kho, hỏa tốc*), sai chính tả, cắt tên hãng, trống tiêu đề.
3. **Lệch pha ảnh–chữ:** Một kênh hỏng làm ảnh và chữ không còn ăn nhập.
4. **Nhiễu nhãn (10–30%):** Dữ liệu lớn gán nhãn bán tự động nên lúc học bị gán sai 10%–30% cặp.

### 3. Tại sao cách cũ (`Naive Fusion`) bị hỏng?
Hãy tưởng tượng có **2 giám khảo**: *Ông Ảnh* và *Ông Chữ*. Cách cũ luôn chia điểm theo tỷ lệ cố định. Khi *Ông Chữ* bị spam SEO làm loạn (hoặc *Ông Ảnh* bị banner che mắt), máy vẫn cố nghe theo nên bị kéo sai theo (Spam SEO làm `Naive Fusion` tụt thảm xuống F1 = `0,5922`).

### 4. Mô hình đề xuất `NAM-PM` giải quyết bằng 4 bước:
1. **CLIP (Ngôn ngữ chung):** Biến ảnh và tiêu đề (Anh/Việt) thành vector **512 con số** trong cùng không gian.
2. **12 tín hiệu khám sức khỏe (không cần nhãn):** Tự đo 6 dấu hiệu của ảnh (độ mờ Laplacian, viền màu 18% bắt banner, ảnh phẳng...) và 6 dấu hiệu của chữ (tỷ lệ từ khóa spam SEO, độ dài, mã số...).
3. **Trọng tài `QCA-Gate` + Cầu nối `Cross-Modal Bridge`:**
   - `QCA-Gate` tự chia điểm tin cậy sao cho `g_img + g_txt = 100%` (Banner KM → hạ ảnh xuống **17,4%**, tin chữ **82,6%**; Spam SEO / Mất chữ → đẩy ảnh lên **71%–91,7%**).
   - `Cross-Modal Bridge` đối chiếu chéo **Ảnh của shop mất chữ với Tiêu đề sạch của shop đối diện**, nên thắng luôn cả mô hình thuần ảnh!
4. **Huấn luyện chịu đòn (`Modality Dropout` + `NAM-Loss`):**
   - Mỗi batch huấn luyện cố tình làm nhiễu 28% ảnh + 28% chữ thật để rèn `QCA-Gate`.
   - Hàm `NAM-Loss` (Symmetric Cross-Entropy + Warmup Re-weighting) giúp mạng học quy luật sạch ở 4 epoch đầu, rồi tự hạ trọng số các mẫu có sai số vọt bất thường (nghi là nhãn sai).

---

## PHẦN 4: TỪ ĐIỂN BỎ TÚI 10 THUẬT NGỮ HỌC MÁY PHẢI BIẾT

| # | Thuật ngữ | Giải thích bình dân (1–2 dòng dễ nhớ) | Áp vào đồ án mình |
| :---: | :--- | :--- | :--- |
| 1 | **Embedding (Vector đặc trưng)** | Biến 1 bức ảnh hay 1 câu chữ thành dãy số (512 số) để máy tính tính được độ giống nhau bằng phép nhân vector. | CLIP biến ảnh & tiêu đề thành vector 512 chiều. |
| 2 | **CLIP & Multilingual CLIP** | Mô hình AI đã học sẵn trên 400 triệu cặp ảnh–chữ; bản đa ngôn ngữ hiểu được cả tiếng Việt. | Dùng trích xuất đặc trưng cho cả Amazon (Anh) & Lazada (Việt). |
| 3 | **F1-score (0 → 1)** | Điểm trung bình hài hòa giữa Precision (đoán khớp có đúng không) và Recall (có bỏ sót cặp khớp nào không). | Thước đo chính: NAM-PM đạt **0,9643** (sạch) và **0,9458** (50% nhiễu). |
| 4 | **ROC-AUC (0,5 → 1)** | Khả năng xếp hạng tách biệt cặp khớp lên trên cặp khác (0,5 = tung đồng xu; >0,9 = rất giỏi). | Lazada VN Zero-Shot: NAM-PM đạt **0,9099** vs Naive sụp **0,4586**. |
| 5 | **Bootstrap 95% CI** | Lấy mẫu lặp lại 1.000 lần để kiểm tra xem mô hình thắng thật hay chỉ ăn may. | Khoảng tin cậy `[0,9599; 0,9681]` không chồng lấn Naive → thắng có ý nghĩa thống kê! |
| 6 | **Data Leakage (Rò rỉ dữ liệu)** | Sản phẩm trong đề thi (Test) vô tình xuất hiện trong đề ôn (Train) làm điểm số cao giả tạo. | Nhóm phát hiện & xóa **33 `item_id` trùng** ở ABO gốc → **0% rò rỉ**. |
| 7 | **Ablation Study (Nghiên cứu cắt bỏ)** | Tắt từng bộ phận của mô hình (tắt SCE, tắt QCA-Gate...) để chứng minh từng bộ phận đều đóng góp thật. | Naive `0,9533` → Gate `0,9588` → No-SCE `0,9638` → Full `0,9643`. |
| 8 | **Memorization (Ghi nhớ nhiễu)** | Mạng học sâu học thuộc lòng luôn cả những mẫu bị gán nhãn sai trong tập Train. | Khắc phục bằng hàm lỗi **NAM-Loss** (SCE + Warmup Re-weighting). |
| 9 | **Zero-Shot** | Lấy mô hình đã học ở miền A (Amazon tiếng Anh) đem chạy thẳng trên miền B (Lazada tiếng Việt) **không cần train lại**. | Chứng minh khả năng tổng quát hóa sang sàn TMĐT Việt Nam. |
| 10 | **Hard Negative (Phủ định khó)** | Hai sản phẩm KHÁC nhau nhưng cùng hãng, cùng loại hàng (rất dễ đánh lừa AI). | Tập Test ABO có **1.318 cặp khó** (16,9%); NAM-PM tăng độ chính xác **+3,11%**. |

---

## PHẦN 5: LỘ TRÌNH TỰ HỌC 3 NGÀY ĐỂ TỰ TIN BẢO VỆ (TỔNG 5 GIỜ)

### Ngày 1 (2 giờ) — Hiểu bản chất & Thuộc 5 con số vàng
- Xem hết video `Giai_Thich_Toan_Bo_Do_An_Nhom14.mp4` (9 phút) — xem lại 2 lần nếu cần.
- Đọc lại **Phần 3 & Phần 4** của sổ tay này cho tới khi bạn tự nói lại được bằng lời của mình câu: *"QCA-Gate là gì và tại sao nó hơn Naive Fusion?"*.
- Nhớ đúng **5 con số vàng**:
  1. Tập sạch ABO: **F1 = 0,9643** (ROC-AUC 0,9926, trễ **0,007 ms/cặp**).
  2. Nhiễu hỗn hợp 50%: **F1 = 0,9458** (hơn Naive **+6,23%**, hơn Naive+NoiseAug **+3,52%**).
  3. Spam SEO / Thiếu chữ: hơn Naive **+30,02% F1**; `g_img` tự dịch chuyển **17,4%** (Banner) ↔ **91,7%** (Mất chữ).
  4. Nhiễu nhãn 30% + Nhiễu đầu vào 30%: **F1 = 0,9233** (+3,47%).
  5. Lazada VN 2024 Zero-Shot: **ROC-AUC = 0,9099** (vs Naive **0,4586**), Spam SEO tiếng Việt **+10,72% F1**.

### Ngày 2 (2 giờ) — Tập nói Slide & Bấm thử Web Demo
- Mở `presentation/ThuyetTrinh_Nhom14_NAM_PM.pptx`. Ở phía dưới mỗi slide có ô **Notes (Speaker Notes)** viết sẵn từng câu nói và thời lượng — tập đọc to thành tiếng 2 lượt (bấm đồng hồ sao cho cả nhóm nói gọn trong 12–14 phút).
- Nhấp đúp `Mo_Demo_Nhom14.bat` và tự tay thao tác thử **3 lần** kịch bản Chảo SUNHOUSE:
  1. Bật **Banner Shopee/LazMall** → xem kết quả KHỚP 99,9%.
  2. Đổi sang **Mất ảnh hoàn toàn** → nhìn thanh `g_img` tụt xuống, `g_txt` vọt lên.
  3. Đổi sang **Spam SEO tiếng Việt** → nhìn thanh `g_img` vọt lên trở lại!

### Ngày 3 (1 giờ) — Luyện 5 câu phản biện "tủ" của giảng viên
Mở `presentation/Kich_ban_Thuyet_trinh_va_QA.docx`, đọc thuộc ý chính của 5 câu hỏi xác suất xuất hiện cao nhất:
1. *Sao TF-IDF trên tập sạch cao hơn (0,9901)?* → Do ABO sạch cắt nguyên cụm từ giống hệt nhau; ra Shopee/Lazada spam/sai chính tả/khác từ vựng là TF-IDF gãy ngay.
2. *Sao biết thắng nhờ QCA-Gate chứ không chỉ nhờ thêm dữ liệu nhiễu?* → Vì nhóm đã đối chứng với `M4b_Naive_Fusion_NoiseAug` (cùng 28%+28% nhiễu), NAM-PM vẫn thắng +3,52% đến +9,13%.
3. *Sao không dùng `train_test_split` ngẫu nhiên?* → Sẽ gây rò rỉ dữ liệu (`item_id` trùng); nhóm thậm chí đã loại 33 mã trùng từ ABO gốc.
4. *Ca lỗi combo 3 chai vs 1 chai sửa thế nào?* → Ghép thêm OCR đọc số lượng đóng gói & thuộc tính bảng (dung tích, SKU, giá).
5. *Áp dụng thực tế cho hàng triệu sản phẩm chạy kịp không?* → Kịp! Tầng 1 dùng FAISS lọc Top-20 ứng viên trong vài ms; Tầng 2 chạy NAM-PM chỉ tốn **0,007 ms/cặp**.

---

## PHẦN 6: CHECKLIST 5 VIỆC NGÀY LÊN PHÒNG BẢO VỆ
- [ ] Sạc đầy pin laptop + kiểm tra Wi-Fi/4G (Demo vẫn chạy tốt hoàn toàn offline trên `http://127.0.0.1:7860`!).
- [ ] Nhấp đúp `Mo_Demo_Nhom14.bat` trước giờ báo cáo 5 phút để trình duyệt mở sẵn.
- [ ] Mở sẵn `ThuyetTrinh_Nhom14_NAM_PM.pptx` ở chế độ **Presenter View** (bạn nhìn thấy Speaker Notes trên laptop, máy chiếu chỉ hiện Slide đẹp!).
- [ ] Chuẩn bị sẵn bản in/PDF `report_latex/main.pdf` và `Bao_cao_Duyet_Tien_Do_Nhom14.docx`.
- [ ] Tự tin, nói chậm rãi, chỉ tay thẳng vào biểu đồ QCA-Gate và màn hình Demo khi trình bày!
"""
    md_path = OUT_DIR / "Huong_dan_Tu_A_den_Z_Cho_Nguoi_Moi.md"
    md_path.write_text(md, encoding="utf-8")

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.0)
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(11.5)

    for line in md.splitlines():
        s = line.strip()
        if not s or s == "---" or s.startswith("| :---"):
            continue
        if s.startswith("# "):
            p = doc.add_heading(s[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
        elif s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.7)
            r = p.add_run(s[2:].replace("**", "").replace("`", ""))
            r.italic = True
            r.font.color.rgb = DocRGB(6, 61, 121)
        else:
            doc.add_paragraph(s.replace("**", "").replace("`", ""))

    docx_path = OUT_DIR / "Huong_dan_Tu_A_den_Z_Cho_Nguoi_Moi.docx"
    doc.save(docx_path)
    return md_path, docx_path


def main() -> None:
    md_path, docx_path = build_study_handbook()
    print(f"[Handbook] Created: {md_path} | {docx_path}")
    mp4_path, dur = build_video()
    mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[Video] DONE! {mp4_path} | Size: {mb:.2f} MB | Duration: {int(dur//60)}m {int(dur%60)}s")


if __name__ == "__main__":
    main()
