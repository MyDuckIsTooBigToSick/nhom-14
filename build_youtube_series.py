"""Build a 5-Episode Animated YouTube-Style Vietnamese Tutorial Series (1280x720, 24fps)
explaining Group 14's Machine Learning project (NAM-PM) from absolute zero.

Each episode focuses on ONE topic (~2-3 minutes), with real programmatic animations
(sliding blocks, animated mouse cursor, laser scanner, live shifting QCA-Gate bars,
glowing chart spotlights, Teacher-Student Q&A bubbles) + soft lo-fi chord bed!
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw

from src.config import DATA_DIR, FIGURES_DIR, ROOT_DIR
from src.noise_engine import (
    add_blur_and_pixel_noise,
    add_promo_banner,
    make_missing_image,
)
from video_engine import (
    BG_CARD,
    BG_CARD2,
    BG_DARK,
    BLUE,
    BORDER_SOFT,
    CYAN,
    F,
    GREEN,
    GREEN_DARK,
    MUTED,
    ORANGE,
    PURPLE,
    RED,
    RED_DARK,
    WHITE,
    YELLOW,
    Beat,
    W,
    H,
    blend_color,
    clamp01,
    compile_episode,
    draw_arrow,
    draw_badge,
    draw_box,
    draw_cursor,
    draw_live_bar,
    draw_phone_card,
    draw_spotlight_overlay,
    draw_text_centered,
    draw_text_left,
    ease_in_out,
    ease_out,
    lerp,
    new_canvas,
    paste_img_fit,
    sub_t,
)

SERIES_DIR = ROOT_DIR / "video_huong_dan" / "Series_YouTube_5_Tap"
CACHE_DIR = Path(r"C:\Users\leant\.gemini\antigravity\brain\5a3efc7a-f263-4b80-9d2a-822499946f94\scratch\yt_tts_cache")
PREVIEW_DIR = Path(r"C:\Users\leant\.gemini\antigravity\brain\5a3efc7a-f263-4b80-9d2a-822499946f94\scratch\yt_keyframes")


def _load_assets() -> Dict[str, Image.Image]:
    """Pre-load real Lazada VN photos, corrupted versions, charts, and Demo UI screenshot."""
    assets: Dict[str, Image.Image] = {}
    pan1_p = DATA_DIR / "vn_lazada" / "images" / "home_lifestyle__2414012955_1.jpg"
    pan2_p = DATA_DIR / "vn_lazada" / "images" / "home_lifestyle__2414012955_2.jpg"
    pan1 = Image.open(pan1_p).convert("RGB")
    pan2 = Image.open(pan2_p).convert("RGB")
    assets["pan1"] = pan1
    assets["pan2"] = pan2
    assets["pan2_banner"] = add_promo_banner(pan2, random.Random(42), severity=0.85)
    assets["pan2_blur"] = add_blur_and_pixel_noise(pan2, random.Random(42), severity=0.85)
    assets["pan2_missing"] = make_missing_image(pan2.size)

    for key, fname in [
        ("fig4", "fig4_input_noise_curves.png"),
        ("fig5", "fig5_adaptive_gate_behavior.png"),
        ("fig9", "fig9_vn_lazada_zeroshot.png"),
        ("demo", "demo_ui_screenshot.png"),
    ]:
        p = FIGURES_DIR / fname
        if p.exists():
            assets[key] = Image.open(p).convert("RGB")
    return assets


def _make_intro_beat(ep_tag: str, ep_num: str, big_title: str, subtitle: str, accent, caption: str) -> Beat:
    def render(t: float) -> Image.Image:
        img, d = new_canvas(ep_tag, big_title)
        p1 = ease_out(sub_t(t, 0.0, 0.35))
        p2 = ease_out(sub_t(t, 0.25, 0.65))
        # Animated giant glowing episode pill
        y_off = int(lerp(60, 0, p1))
        draw_badge(d, W // 2 - 115, 140 + y_off, 230, 52, ep_num, fill=accent, fg=BG_DARK, sz=24)
        draw_text_centered(d, W // 2, 225 + y_off, 1020, big_title, F(44, bold=True), WHITE, gap=10)
        # Expanding accent line
        lw = int(lerp(0, 320, p2))
        if lw > 4:
            d.rounded_rectangle((W // 2 - lw // 2, 355, W // 2 + lw // 2, 362), radius=3, fill=accent)
        if p2 > 0.05:
            col = blend_color(BG_DARK, MUTED, p2)
            draw_text_centered(d, W // 2, 392, 920, subtitle, F(24, bold=False), col, gap=8)
        return img
    return Beat(caption=caption, render_fn=render, pause_after=0.55)


def _make_outro_beat(ep_tag: str, topic: str, done_txt: str, next_txt: str, accent, caption: str) -> Beat:
    def render(t: float) -> Image.Image:
        img, d = new_canvas(ep_tag, topic)
        p1 = ease_out(sub_t(t, 0.0, 0.4))
        p2 = ease_out(sub_t(t, 0.35, 0.8))
        y1 = int(lerp(40, 0, p1))
        draw_box(d, 190, 145 + y1, 900, 175, fill=GREEN_DARK, outline=GREEN, lw=3, r=22)
        draw_text_centered(d, W // 2, 180 + y1, 820, done_txt, F(30, bold=True), WHITE, gap=8)
        if p2 > 0.05:
            y2 = int(lerp(40, 0, p2))
            draw_box(d, 240, 365 + y2, 800, 160, fill=BG_CARD2, outline=accent, lw=3, r=22)
            draw_text_centered(d, W // 2, 405 + y2, 740, next_txt, F(25, bold=True), accent, gap=8)
        return img
    return Beat(caption=caption, render_fn=render, pause_after=0.7)


# ==============================================================================
# TẬP 1: LATEX LÀ GÌ? CÁCH DÙNG OVERLEAF & BẢN ĐỒ THƯ MỤC
# ==============================================================================

def build_ep1() -> List[Beat]:
    ep = "TẬP 1 / 5"
    top = "LaTeX là gì? Nhìn 1 lần hiểu ngay + Cách sửa trên Overleaf"
    beats: List[Beat] = []

    # Beat 0: Intro
    beats.append(_make_intro_beat(
        ep, "TẬP 01 / 05",
        "LaTeX là gì?\nHiểu trong 2 phút — Không cần biết code!",
        "Xem xong tập này: bạn biết rõ LaTeX khác gì Word, sửa chữ trên Overleaf & mở đúng file",
        CYAN,
        "Chào bạn! Đừng bị ngợp bởi cả đống file nữa. Chúng ta chia nhỏ ra 5 video ngắn, mỗi video chỉ nói đúng 1 thứ siêu dễ hiểu. Tập 1 này chỉ giải mã đúng 2 việc: LaTeX là gì, và trong máy bạn có những file nào!",
    ))

    # Beat 1: Word vs LaTeX animated comparison
    def r_word_vs_latex(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        p_left = ease_out(sub_t(t, 0.0, 0.35))
        p_right = ease_out(sub_t(t, 0.38, 0.78))
        # Left card: Word (slight shake when mentioning messy layout!)
        shake = int(5 * math.sin(t * 28)) if (0.2 < t < 0.55) else 0
        lx = int(lerp(-420, 80, p_left)) + shake
        draw_box(d, lx, 115, 510, 455, fill=BG_CARD, outline=ORANGE, lw=3, r=20)
        draw_badge(d, lx + 25, 138, 460, 46, "Microsoft Word (Quen thuộc)", fill=ORANGE, fg=BG_DARK, sz=21)
        # Mini crooked document drawing inside Word box
        draw_box(d, lx + 145, 210, 220, 150, fill=WHITE, outline=RED, lw=3, r=8)
        d.rectangle((lx + 165, 232, lx + 340, 244), fill=MUTED)
        d.rectangle((lx + 185, 258, lx + 320, 270), fill=RED)
        d.rectangle((lx + 158, 286, lx + 275, 336), fill=ORANGE)
        draw_text_centered(d, lx + 255, 385, 450, "Tự kéo lề, tự căn hình bằng tay\n50 trang rất dễ bị nhảy trang,\nlệch bảng & sai số trích dẫn!", F(20, bold=False), WHITE, gap=8)

        # Right card: LaTeX (snaps smoothly in with green glow)
        if p_right > 0.02:
            rx = int(lerp(1320, 690, p_right))
            draw_box(d, rx, 115, 510, 455, fill=BG_CARD2, outline=GREEN, lw=3, r=20)
            draw_badge(d, rx + 25, 138, 460, 46, "LaTeX (Chuẩn báo cáo khoa học)", fill=GREEN, fg=BG_DARK, sz=21)
            # Crisp neat book mockup
            draw_box(d, rx + 145, 210, 220, 150, fill=WHITE, outline=GREEN, lw=3, r=8)
            d.rectangle((rx + 170, 232, rx + 340, 244), fill=BLUE)
            d.rectangle((rx + 170, 256, rx + 340, 266), fill=(180, 190, 205))
            d.rectangle((rx + 170, 276, rx + 340, 286), fill=(180, 190, 205))
            d.rectangle((rx + 170, 300, rx + 340, 340), fill=GREEN)
            draw_text_centered(d, rx + 255, 385, 450, "Bạn CHỈ lo gõ chữ tiếng Việt!\nMáy TỰ động làm Mục lục, đánh số\nhình bảng & xuất PDF đẹp như sách!", F(20, bold=True), GREEN, gap=8)
        return img

    beats.append(Beat(
        "Bạn hình dung đơn giản thế này: dùng Word giống như vừa viết văn vừa phải tự tay căn lề kéo ảnh, dài 50 trang là rất dễ nhảy trang lung tung. Còn LaTeX thì bạn chỉ việc gõ nội dung chữ, máy tính tự lo hết chuyện căn lề, làm mục lục và xuất ra file PDF đẹp y như sách in!",
        r_word_vs_latex,
    ))

    # Beat 2: Animated 3-LEGO assembly -> XeLaTeX -> main.pdf
    def r_latex_pipeline(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 78, 1100, "CÁCH LATEX TẠO RA FILE BÁO CÁO main.pdf (50 TRANG)", F(25, bold=True), CYAN)
        p1 = ease_out(sub_t(t, 0.0, 0.30))
        p2 = ease_out(sub_t(t, 0.28, 0.55))
        p3 = ease_out(sub_t(t, 0.52, 0.85))

        # 3 input blocks on left
        inputs = [
            ("chapter1..5.tex", "Nội dung chữ 5 chương", CYAN, 150),
            ("references.bib", "36 tài liệu trích dẫn IEEE", PURPLE, 290),
            ("figures/*.png", "10 biểu đồ sắc nét 300 DPI", ORANGE, 430),
        ]
        for name, sub, col, yy in inputs:
            bx = int(lerp(-300, 70, p1))
            draw_box(d, bx, yy, 310, 110, fill=BG_CARD, outline=col, lw=3, r=16)
            draw_text_centered(d, bx + 155, yy + 20, 280, name, F(20, bold=True, mono=True), col)
            draw_text_centered(d, bx + 155, yy + 58, 280, sub, F(17), WHITE)
            if p2 > 0.05:
                draw_arrow(d, bx + 318, yy + 55, 515, 345, color=col, width=4, progress=p2)

        # Center Compiler Machine
        if p2 > 0.02:
            glow = blend_color(BORDER_SOFT, BLUE, 0.5 + 0.5 * math.sin(t * 14))
            draw_box(d, 520, 250, 250, 190, fill=BG_CARD2, outline=glow, lw=4, r=24)
            draw_text_centered(d, 645, 290, 220, "MÁY BIÊN DỊCH\nXeLaTeX", F(25, bold=True), YELLOW, gap=10)
            draw_text_centered(d, 645, 378, 220, "Tự ghép & căn lề", F(17), MUTED)

        # Output arrow + gleaming PDF
        if p3 > 0.02:
            draw_arrow(d, 778, 345, 910, 345, color=GREEN, width=6, progress=sub_t(t, 0.52, 0.72))
            ox = int(lerp(950, 920, p3))
            draw_box(d, ox, 200, 295, 290, fill=GREEN_DARK, outline=GREEN, lw=4, r=22)
            draw_badge(d, ox + 55, 228, 185, 44, "KẾT QUẢ CUỐI", fill=GREEN, fg=BG_DARK, sz=18)
            draw_text_centered(d, ox + 148, 295, 260, "main.pdf", F(32, bold=True, mono=True), WHITE)
            draw_text_centered(d, ox + 148, 355, 260, "50 trang chuẩn ICTU\n36 trích dẫn IEEE\nĐã biên dịch SẴN!", F(19), WHITE, gap=6)
        return img

    beats.append(Beat(
        "Trong thư mục report_latex có 3 nguyên liệu chính: file chữ các chương đuôi chấm tex, danh sách 36 tài liệu trích dẫn references chấm bib, và 10 hình ảnh. Khi đưa vào máy biên dịch XeLaTeX, nó tự trộn thành file main chấm pdf 50 trang — và tin vui là mình đã biên dịch sẵn cho bạn rồi!",
        r_latex_pipeline,
    ))

    # Beat 3: Overleaf animated walkthrough Part 1 (Upload ZIP)
    def r_overleaf_step1(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        # Browser chrome frame
        draw_box(d, 70, 82, 1140, 515, fill=(24, 34, 52), outline=BORDER_SOFT, lw=2, r=16)
        d.rectangle((70, 82, 1210, 128), fill=(32, 46, 70))
        for i, c in enumerate([RED, YELLOW, GREEN]):
            d.ellipse((94 + i * 24, 98, 108 + i * 24, 112), fill=c)
        draw_box(d, 200, 91, 560, 28, fill=(16, 24, 38), outline=None, r=8)
        d.text((220, 96), "https://www.overleaf.com/project", font=F(15, mono=True), fill=CYAN)

        # Overleaf left sidebar & New Project button
        draw_text_left(d, 110, 150, 900, "KHI THẦY BẢO SỬA CHỮ — KHÔNG CẦN CÀI GÌ! LÀM TRÊN WEB OVERLEAF:", F(22, bold=True), YELLOW)
        draw_badge(d, 110, 215, 240, 54, "+ New Project", fill=GREEN, fg=BG_DARK, sz=21)

        # Dropdown opens at t > 0.35
        p_drop = ease_out(sub_t(t, 0.35, 0.55))
        if p_drop > 0.05:
            draw_box(d, 110, 276, 280, int(140 * p_drop), fill=BG_CARD2, outline=CYAN, lw=2, r=12)
            if p_drop > 0.5:
                d.text((132, 294), "Blank Project", font=F(18), fill=MUTED)
                draw_badge(d, 124, 336, 252, 46, "Upload Project  ← Bấm đây!", fill=CYAN, fg=BG_DARK, sz=17)

        # ZIP file flying into center upload box at t > 0.60
        p_zip = ease_out(sub_t(t, 0.60, 0.92))
        draw_box(d, 460, 215, 690, 330, fill=(18, 26, 42), outline=GREEN if p_zip > 0.7 else BORDER_SOFT, lw=3, r=18)
        draw_text_centered(d, 805, 245, 620, "Kéo thả file ZIP này lên Overleaf:", F(22, bold=True), WHITE)
        zx = int(lerp(460, 525, p_zip))
        zy = int(lerp(490, 320, p_zip))
        if p_zip > 0.05:
            draw_box(d, zx, zy, 560, 95, fill=GREEN_DARK, outline=GREEN, lw=3, r=14)
            draw_text_centered(d, zx + 280, zy + 20, 520, "Nhom14_BaoCao_LaTeX_Overleaf.zip", F(22, bold=True, mono=True), WHITE)
            draw_text_centered(d, zx + 280, zy + 56, 520, "9,09 MB  ·  Sẵn sàng tải lên 1 chạm!", F(17), GREEN)

        # Animated cursor clicking "+ New Project" then "Upload Project"
        if t < 0.35:
            cx = lerp(700, 230, ease_in_out(sub_t(t, 0.0, 0.28)))
            cy = lerp(480, 242, ease_in_out(sub_t(t, 0.0, 0.28)))
            clk = sub_t(t, 0.28, 0.35)
        else:
            cx = lerp(230, 250, ease_in_out(sub_t(t, 0.38, 0.56)))
            cy = lerp(242, 358, ease_in_out(sub_t(t, 0.38, 0.56)))
            clk = sub_t(t, 0.56, 0.65)
        draw_cursor(d, cx, cy, clicking=clk)
        return img

    beats.append(Beat(
        "Giả sử hôm sau thầy bảo bạn sửa một câu trong báo cáo thì sao? Đừng lo cài phần mềm gì hết! Bạn cứ vào trang web Overleaf chấm com, bấm New Project, chọn Upload Project, rồi thả file Nhom14 BaoCao LaTeX Overleaf chấm zip lên là xong bước 1.",
        r_overleaf_step1,
    ))

    # Beat 4: Overleaf Part 2 (Menu -> XeLaTeX -> Edit -> Recompile)
    def r_overleaf_step2(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_box(d, 50, 82, 1180, 515, fill=(20, 29, 46), outline=BORDER_SOFT, lw=2, r=16)
        # Top Overleaf toolbar
        d.rectangle((50, 82, 1230, 134), fill=(30, 42, 64))
        draw_badge(d, 68, 92, 110, 32, "Menu", fill=YELLOW if t < 0.48 else BLUE, fg=BG_DARK if t < 0.48 else WHITE, sz=16)
        d.text((200, 97), "chapters / chapter1.tex", font=F(17, mono=True), fill=WHITE)
        draw_badge(d, 740, 90, 175, 36, "Recompile", fill=GREEN, fg=BG_DARK, sz=17)
        draw_badge(d, 935, 90, 165, 36, "Download PDF", fill=CYAN, fg=BG_DARK, sz=16)

        # Left pane: code editor
        draw_box(d, 70, 152, 570, 425, fill=(13, 19, 31), outline=BORDER_SOFT, lw=1, r=10)
        d.text((90, 170), "% Chương 1: Tổng quan đề tài", font=F(16, mono=True), fill=MUTED)
        d.text((90, 205), "\\section{Bối cảnh đề tài}", font=F(17, mono=True), fill=CYAN)
        # Typing animation in editor
        typed_full = "Sự bùng nổ của Shopee và Lazada..."
        n_ch = int(len(typed_full) * sub_t(t, 0.45, 0.72))
        d.text((90, 250), typed_full[:n_ch] + ("|" if (0.45 < t < 0.75) else ""), font=F(18, mono=True), fill=WHITE)
        d.text((90, 310), "→ Sửa chữ tiếng Việt y như Notepad!", font=F(18, bold=True), fill=GREEN)

        # Right pane: PDF preview lights up after Recompile
        p_pdf = ease_out(sub_t(t, 0.76, 0.96))
        draw_box(d, 665, 152, 545, 425, fill=WHITE if p_pdf > 0.3 else (32, 42, 58), outline=GREEN if p_pdf > 0.3 else BORDER_SOFT, lw=3, r=10)
        if p_pdf > 0.3:
            draw_text_centered(d, 938, 195, 460, "CHƯƠNG 1\nTỔNG QUAN VỀ ĐỀ TÀI", F(24, bold=True), (15, 40, 90), gap=6)
            draw_text_centered(d, 938, 295, 460, "Sự bùng nổ của Shopee và Lazada...", F(19), (30, 35, 45))
            draw_badge(d, 780, 480, 315, 46, "OK! Xuất main.pdf xong!", fill=GREEN, fg=BG_DARK, sz=19)
        else:
            draw_text_centered(d, 938, 330, 460, "Xem trước PDF tại đây", F(22), MUTED)

        # Menu popup showing Compiler = XeLaTeX during first half
        if 0.08 < t < 0.50:
            draw_box(d, 68, 138, 330, 175, fill=BG_CARD2, outline=YELLOW, lw=3, r=14)
            d.text((88, 156), "Cài đặt dự án (Bắt buộc!)", font=F(17, bold=True), fill=YELLOW)
            d.text((88, 194), "Compiler:", font=F(17), fill=WHITE)
            draw_badge(d, 185, 186, 190, 38, "XeLaTeX (OK)", fill=GREEN, fg=BG_DARK, sz=18)
            d.text((88, 248), "Chọn XeLaTeX để hiện\nchuẩn tiếng Việt!", font=F(16), fill=CYAN)

        # Animated cursor
        if t < 0.45:
            cx = lerp(500, 270, ease_in_out(sub_t(t, 0.0, 0.25)))
            cy = lerp(420, 205, ease_in_out(sub_t(t, 0.0, 0.25)))
            clk = sub_t(t, 0.25, 0.34)
        else:
            cx = lerp(270, 825, ease_in_out(sub_t(t, 0.62, 0.76)))
            cy = lerp(205, 108, ease_in_out(sub_t(t, 0.62, 0.76)))
            clk = sub_t(t, 0.76, 0.85)
        draw_cursor(d, cx, cy, clicking=clk)
        return img

    beats.append(Beat(
        "Nhớ đúng 1 mẹo duy nhất trên Overleaf: bấm nút Menu góc trái trên, đổi mục Compiler sang XeLaTeX để tiếng Việt hiển thị chuẩn không bị lỗi dấu. Rồi bạn bấm vào chương muốn sửa, gõ chữ như Notepad, ấn nút xanh Recompile là tải ngay bản PDF mới về nộp!",
        r_overleaf_step2,
    ))

    # Beat 5: Interactive Folder Tour (1 lights up at a time!)
    def r_folder_tour(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1100, "TRONG THƯ MỤC DỰ ÁN — BẠN CHỈ CẦN NHỚ ĐÚNG 4 CHỖ NÀY!", F(24, bold=True), CYAN)
        items = [
            ("1. report_latex/main.pdf", "Báo cáo 50 trang chuẩn ICTU\n→ Dùng để IN NỘP cho thầy", BLUE),
            ("2. presentation/*.pptx", "Bộ 17 Slide ít chữ + Kịch bản Q&A\n→ Dùng để CHIẾU LÊN BẢNG", GREEN),
            ("3. src/  &  data/", "Code AI Python + Dữ liệu thật\n→ Dùng làm MINH CHỨNG nếu thầy hỏi", ORANGE),
            ("4. Mo_Demo_Nhom14.bat", "Nút bấm 1 chạm mở Web Demo\n→ NHẤP ĐÚP là tự chạy ngay!", RED),
        ]
        active = min(3, int(t * 4.0))
        for i, (fn, desc, col) in enumerate(items):
            col_i = i % 2
            row_i = i // 2
            x = 75 + col_i * 580
            y = 140 + row_i * 235
            is_act = (i == active)
            is_seen = (i <= active)
            bg = BG_CARD2 if is_act else BG_CARD
            ol = col if is_act else (BORDER_SOFT if is_seen else (28, 38, 56))
            lw = 5 if is_act else 2
            draw_box(d, x, y, 545, 200, fill=bg, outline=ol, lw=lw, r=20)
            if is_seen:
                draw_badge(d, x + 22, y + 22, 500, 46, fn, fill=col if is_act else (38, 52, 78), fg=BG_DARK if is_act else WHITE, sz=20)
                draw_text_centered(d, x + 272, y + 92, 480, desc, F(21, bold=is_act), WHITE if is_act else MUTED, gap=8)
        return img

    beats.append(Beat(
        "Còn trên máy tính của bạn, đừng nhìn hết cho rối, nhớ đúng 4 chỗ thôi: report_latex chứa bản PDF 50 trang để nộp; presentation chứa 17 Slide để chiếu; src và data là code cùng dữ liệu thật; còn file Mo Demo Nhom14 chấm bat thì cứ nhấp đúp chuột là mở ngay Web Demo!",
        r_folder_tour,
    ))

    # Beat 6: Outro
    beats.append(_make_outro_beat(
        ep, top,
        "XONG TẬP 1: Bạn đã hiểu LaTeX & mọi file trong máy!",
        "Xem tiếp TẬP 2 → Bài toán Shopee/Lazada & vì sao AI thường bị lừa?",
        CYAN,
        "Thấy chưa, LaTeX chỉ đơn giản thế thôi! Khi nào sẵn sàng, bạn bấm mở tiếp Tập 2 để xem đồ án này giải quyết bài toán thực tế gì trên Shopee và Lazada nhé!",
    ))
    return beats


# ==============================================================================
# TẬP 2: BÀI TOÁN SHOPEE / LAZADA & 4 LOẠI NHIỄU (CHUYỆN 2 GIÁM KHẢO)
# ==============================================================================

def build_ep2(assets: Dict[str, Image.Image]) -> List[Beat]:
    ep = "TẬP 2 / 5"
    top = "Bài toán Shopee/Lazada & Vì sao AI thông thường bị lừa?"
    beats: List[Beat] = []

    beats.append(_make_intro_beat(
        ep, "TẬP 02 / 05",
        "Đồ án này giải quyết chuyện gì\ntrên Shopee và Lazada?",
        "Hiểu rõ bài toán, 4 loại nhiễu thực tế & câu chuyện '2 vị giám khảo' cực dễ nhớ",
        ORANGE,
        "Chào mừng bạn tới Tập 2! Quên hết các công thức phức tạp đi, hôm nay ta nói chuyện ngay về thứ ngày nào bạn cũng lướt: mua hàng trên Shopee và Lazada!",
    ))

    # Beat 1: Real SUNHOUSE pan in 2 phone mockups -> CÙNG 1 SẢN PHẨM!
    def r_two_shops(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        p1 = ease_out(sub_t(t, 0.0, 0.35))
        p2 = ease_out(sub_t(t, 0.45, 0.80))
        x_l = lerp(-360, 120, p1)
        x_r = lerp(1300, 810, p1)
        draw_phone_card(img, x_l, 95, 350, 495, "SHOP A  ·  LAZADA VN", assets["pan1"], "Chảo chống dính Ultra titanium SUNHOUSE ST26B", accent=CYAN)
        draw_phone_card(img, x_r, 95, 350, 495, "SHOP B  ·  SHOPEE VN", assets["pan2"], "[Chính Hãng] Chảo Ultra titanium ST26B", accent=ORANGE)

        # Middle badge morphs from "?" to "CÙNG 1 SP!"
        if t < 0.55:
            draw_badge(d, 545, 290, 190, 90, "?", fill=BLUE, fg=WHITE, sz=50)
        else:
            draw_badge(d, 505, 285, 270, 95, "CÙNG 1 SẢN PHẨM!", fill=GREEN, fg=BG_DARK, sz=22)
            draw_text_centered(d, 640, 398, 280, "Bài toán:\nĐối khớp sản phẩm", F(19, bold=True), YELLOW, gap=6)
        return img

    beats.append(Beat(
        "Bạn nhìn lên màn hình: Shop A và Shop B cùng bán đúng một chiếc chảo chống dính SUNHOUSE thật từ Lazada Việt Nam. Nhưng ảnh chụp góc khác nhau, tên gọi cũng hơi khác. Nhiệm vụ của AI là nhìn vào 2 tin đăng và phán chính xác: có phải CÙNG MỘT SẢN PHẨM hay không!",
        r_two_shops,
    ))

    # Beat 2: LIVE Image Noise transformations on real SUNHOUSE pan!
    def r_img_noise(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 78, 1100, "NHIỄU 1: HÌNH ẢNH BỊ PHÁ HỦY TRÊN SÀN TMĐT", F(25, bold=True), ORANGE)
        # Switch live photo every 1/3 of beat!
        if t < 0.36:
            ph = assets["pan2_banner"]
            st = ("DÍNH BANNER FLASH SALE / FREESHIP!", RED)
            note = "Shop dán khung đỏ vàng đè kín lên sản phẩm"
        elif t < 0.70:
            ph = assets["pan2_blur"]
            st = ("ẢNH BỊ MỜ / NHIỄU RUNG TAY!", ORANGE)
            note = "Chụp vội bằng điện thoại thiếu sáng, nhòe chi tiết"
        else:
            ph = assets["pan2_missing"]
            st = ("MẤT ẢNH / LINK ẢNH LỖI!", RED)
            note = "Link ảnh chết → máy chỉ nhận 1 ô xám trơn!"

        draw_phone_card(img, 140, 125, 370, 465, "SHOP B (ẢNH THỰC TẾ)", ph, "Chảo chống dính SUNHOUSE ST26B", accent=st[1], status_pill=st)
        draw_box(d, 570, 165, 620, 360, fill=BG_CARD, outline=st[1], lw=3, r=20)
        draw_badge(d, 600, 195, 560, 48, st[0], fill=st[1], fg=WHITE, sz=20)
        draw_text_centered(d, 880, 280, 540, note, F(25, bold=True), WHITE, gap=10)
        draw_text_centered(d, 880, 415, 540, "→ Trong đồ án, ta tiêm NHIỄU THẬT\nthẳng vào ảnh gốc như thế này!", F(20), CYAN, gap=6)
        return img

    beats.append(Beat(
        "Nhưng dữ liệu ngoài đời không đẹp như trong sách! Đầu tiên là nhiễu hình ảnh: shop dán khung đỏ FREESHIP, FLASH SALE che mất cái chảo, hoặc ảnh chụp rung tay mờ tịt, thậm chí link ảnh bị lỗi thành một khung xám trơn!",
        r_img_noise,
    ))

    # Beat 3: LIVE Text Noise (SEO Spam + Missing)
    def r_txt_noise(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 78, 1100, "NHIỄU 2 & 3: SPAM TỪ KHÓA SEO & LỆCH PHA ẢNH–CHỮ", F(25, bold=True), CYAN)
        draw_box(d, 110, 145, 1060, 130, fill=BG_CARD, outline=GREEN, lw=2, r=18)
        d.text((140, 162), "Tiêu đề sạch ban đầu:", font=F(18, bold=True), fill=GREEN)
        d.text((140, 200), "Chảo chống dính Ultra titanium SUNHOUSE ST20-26B", font=F(26, bold=True), fill=WHITE)

        draw_arrow(d, 640, 282, 640, 336, color=RED, width=5, progress=ease_out(sub_t(t, 0.12, 0.35)))

        # Spam title card
        draw_box(d, 110, 345, 1060, 225, fill=RED_DARK, outline=RED, lw=3, r=18)
        if t < 0.72:
            d.text((140, 365), "Tiêu đề ngoài Shopee thực tế (Spam SEO + Sai chính tả):", font=F(18, bold=True), fill=YELLOW)
            spam_tags = ["XẢ KHO", "GIÁ RẺ", "FREESHIP XTRA", "HỎA TỐC", "BÁN CHẠY"]
            for i, tg in enumerate(spam_tags):
                if t > 0.22 + i * 0.08:
                    draw_badge(d, 140 + i * 202, 412, 186, 44, tg, fill=RED, fg=WHITE, sz=17)
            d.text((140, 480), "chao chong dnh gia re sieu ben freeship hoa toc xa kho...", font=F(23, bold=True), fill=WHITE)
        else:
            draw_text_centered(d, 640, 420, 960, "[ TIÊU ĐỀ BỊ BỎ TRỐNG HOÀN TOÀN! ]\n→ Ảnh và chữ bị đứt gãy ngữ nghĩa (Lệch pha chéo)", F(26, bold=True), YELLOW, gap=10)
        return img

    beats.append(Beat(
        "Tiếp theo là nhiễu văn bản: người bán nhồi nhét hàng loạt từ khóa rác như xả kho, giá rẻ, freeship xtra, hỏa tốc, viết sai chính tả, hoặc quên ghi luôn tiêu đề. Khi đó hình ảnh và tiêu đề mất hẳn liên kết với nhau!",
        r_txt_noise,
    ))

    # Beat 4: Label Noise (30% flipped labels!)
    def r_label_noise(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 78, 1100, "NHIỄU 4: NHIỄU NHÃN LÚC HUẤN LUYỆN (10% – 30% BỊ GÁN NHẦM)", F(24, bold=True), RED)
        draw_text_centered(d, W // 2, 122, 1000, "Vì có hàng chục nghìn cặp sản phẩm, dữ liệu thường gán nhãn tự động → bị nhầm!", F(20), MUTED)

        flipped = {2, 5, 8}  # 3 out of 10 = 30%
        for i in range(10):
            c = i % 5
            r = i // 5
            x = 95 + c * 225
            y = 190 + r * 195
            is_flip = (i in flipped) and (t > 0.35 + (i % 3) * 0.12)
            col = RED if is_flip else GREEN
            bg = RED_DARK if is_flip else GREEN_DARK
            draw_box(d, x, y, 195, 160, fill=bg, outline=col, lw=3, r=16)
            draw_text_centered(d, x + 97, y + 24, 175, f"Cặp SP #{i+1}", F(19, bold=True), WHITE)
            if is_flip:
                draw_badge(d, x + 22, y + 72, 150, 38, "GÁN NHẦM!", fill=RED, fg=WHITE, sz=17)
                draw_text_centered(d, x + 97, y + 120, 175, "Khớp → Khác", F(16, bold=True), YELLOW)
            else:
                draw_badge(d, x + 22, y + 72, 150, 38, "Nhãn đúng", fill=GREEN, fg=BG_DARK, sz=17)
        return img

    beats.append(Beat(
        "Và loại nhiễu thứ 4 rất đau đầu: nhiễu nhãn lúc dạy AI. Vì có hàng chục nghìn cặp, người ta không thể ngồi chấm bằng tay hết được, nên khoảng 10 đến 30 phần trăm cặp bị gán nhầm nhãn! Nếu AI học ngây thơ, nó sẽ học thuộc lòng luôn cái sai!",
        r_label_noise,
    ))

    # Beat 5: Story of 2 Judges — why Naive Fusion breaks!
    def r_two_judges(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "CÂU CHUYỆN 2 VỊ GIÁM KHẢO: TẠI SAO AI THƯỜNG BỊ LỪA?", F(25, bold=True), YELLOW)

        # Judge 1 (Image) & Judge 2 (Text)
        draw_box(d, 90, 145, 360, 225, fill=BG_CARD, outline=ORANGE, lw=3, r=20)
        draw_badge(d, 130, 168, 280, 44, "ÔNG GIÁM KHẢO ẢNH", fill=ORANGE, fg=BG_DARK, sz=19)
        draw_text_centered(d, 270, 235, 320, "Nhìn thấy rõ:\nĐÚNG LÀ CÙNG 1 CHẢO!", F(21, bold=True), GREEN, gap=6)

        spam_hit = t > 0.28
        draw_box(d, 830, 145, 360, 225, fill=RED_DARK if spam_hit else BG_CARD, outline=RED if spam_hit else CYAN, lw=3, r=20)
        draw_badge(d, 870, 168, 280, 44, "ÔNG GIÁM KHẢO CHỮ", fill=RED if spam_hit else CYAN, fg=WHITE if spam_hit else BG_DARK, sz=19)
        if spam_hit:
            draw_text_centered(d, 1010, 235, 320, "BỊ SPAM SEO BỊT MẮT!\nPhán bừa: KHÁC NHAU!", F(21, bold=True), RED, gap=6)
        else:
            draw_text_centered(d, 1010, 235, 320, "Đọc tiêu đề sản phẩm", F(21), WHITE)

        # Center Naive Fusion LOCKED 50/50 box
        draw_box(d, 480, 165, 320, 185, fill=BG_CARD2, outline=RED if t > 0.55 else BORDER_SOFT, lw=3, r=18)
        draw_text_centered(d, 640, 188, 290, "Naive Fusion\n(Ghép nối tĩnh)", F(22, bold=True), WHITE, gap=4)
        draw_badge(d, 515, 268, 250, 44, "× KHÓA CỨNG TỶ LỆ!", fill=RED, fg=WHITE, sz=17)

        # Bottom result bar crashing!
        if t > 0.52:
            p_drop = ease_out(sub_t(t, 0.52, 0.88))
            f1_now = lerp(95.3, 59.2, p_drop)
            draw_live_bar(d, 190, 455, 900, 48, f1_now, "Hiệu năng Naive Fusion khi gặp Spam SEO (F1 tụt thảm!)", RED)
            if p_drop > 0.7:
                draw_text_centered(d, 640, 528, 950, "→ 1 ông bị nhiễu là KÉO SAI LUÔN KẾT QUẢ CHUNG!", F(24, bold=True), YELLOW)
        return img

    beats.append(Beat(
        "Bạn hãy tưởng tượng chấm 2 sản phẩm giống như nhờ 2 vị giám khảo: Ông Ảnh và Ông Chữ. Cách làm cũ gọi là Naive Fusion luôn khóa cứng tỷ lệ tin hai ông. Nên hễ Ông Chữ bị spam SEO làm loạn, máy vẫn cố nghe theo — làm điểm F1 tụt cái rụp từ 95 phần trăm xuống chỉ còn 59 phần trăm!",
        r_two_judges,
    ))

    beats.append(_make_outro_beat(
        ep, top,
        "XONG TẬP 2: Bạn đã hiểu rõ bài toán & vì sao cách cũ hỏng!",
        "Xem tiếp TẬP 3 → Bí mật mô hình NAM-PM tự biết né kênh nhiễu!",
        ORANGE,
        "Đó là toàn bộ lý do đồ án này ra đời! Bây giờ bạn bấm xem tiếp Tập 3 để xem mô hình NAM-PM của nhóm mình thông minh ở chỗ nào mà giải được sạch cả 4 loại nhiễu này nhé!",
    ))
    return beats


# ==============================================================================
# TẬP 3: GIẢI MÃ MÔ HÌNH AI NAM-PM SIÊU DỄ HIỂU (HOẠT HÌNH TỪNG BƯỚC!)
# ==============================================================================

def build_ep3(assets: Dict[str, Image.Image]) -> List[Beat]:
    ep = "TẬP 3 / 5"
    top = "Bí mật bên trong mô hình NAM-PM — Hiểu sâu không cần giỏi toán"
    beats: List[Beat] = []

    beats.append(_make_intro_beat(
        ep, "TẬP 03 / 05",
        "Giải mã mô hình AI NAM-PM\ntừng bước cực dễ hiểu!",
        "4 mảnh ghép thông minh: CLIP → Tia quét 12 tín hiệu → Trọng tài QCA-Gate → NAM-Loss",
        GREEN,
        "Chào mừng bạn tới Tập 3 — tập quan trọng nhất để hiểu trái tim của đồ án! Thay vì ném cả sơ đồ rối mắt vào mặt bạn, ta sẽ bóc từng mảnh ghép của mô hình NAM-PM một cách siêu trực quan nhé!",
    ))

    # Beat 1: Step 1 — CLIP = Universal Translator into 512 numbers
    def r_clip(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1100, "BƯỚC 1: CLIP — 'THÔNG DỊCH VIÊN' ĐƯA ẢNH & CHỮ VỀ CÙNG 1 NGÔN NGỮ", F(23, bold=True), CYAN)
        p1 = ease_out(sub_t(t, 0.0, 0.35))
        p2 = ease_out(sub_t(t, 0.35, 0.80))

        # Left inputs
        paste_img_fit(img, assets["pan1"], 85, 145, 220, 185, border=ORANGE)
        draw_badge(d, 85, 342, 220, 34, "Hình ảnh sản phẩm", fill=ORANGE, fg=BG_DARK, sz=16)

        draw_box(d, 85, 415, 280, 130, fill=BG_CARD, outline=CYAN, lw=3, r=16)
        draw_text_centered(d, 225, 442, 250, "\"Chảo chống dính\nSUNHOUSE ST26B\"", F(19, bold=True), WHITE, gap=6)

        draw_arrow(d, 325, 240, 480, 315, color=ORANGE, width=4, progress=p1)
        draw_arrow(d, 375, 475, 480, 375, color=CYAN, width=4, progress=p1)

        # Center CLIP box
        draw_box(d, 490, 250, 230, 190, fill=BG_CARD2, outline=CYAN, lw=4, r=22)
        draw_text_centered(d, 605, 285, 200, "CLIP\nĐa ngôn ngữ", F(26, bold=True), YELLOW, gap=8)
        draw_text_centered(d, 605, 375, 200, "Hiểu cả Anh & Việt!", F(16), GREEN)

        # Right output: animated matching 512D bar spectrum!
        if p2 > 0.05:
            draw_arrow(d, 728, 345, 815, 345, color=GREEN, width=5, progress=sub_t(t, 0.35, 0.55))
            draw_box(d, 825, 155, 390, 380, fill=BG_CARD, outline=GREEN, lw=3, r=20)
            draw_text_centered(d, 1020, 178, 350, "CÙNG KHÔNG GIAN 512 SỐ", F(20, bold=True), GREEN)
            vals_i = [0.78, 0.42, 0.91, 0.25, 0.68, 0.85, 0.50, 0.74]
            vals_t = [0.75, 0.46, 0.88, 0.29, 0.64, 0.82, 0.54, 0.71]
            for i in range(8):
                bx = 860 + i * 40
                hi = int(105 * vals_i[i] * p2)
                ht = int(105 * vals_t[i] * p2)
                d.rounded_rectangle((bx, 345 - hi, bx + 14, 345), radius=4, fill=ORANGE)
                d.rounded_rectangle((bx + 17, 345 - ht, bx + 31, 345), radius=4, fill=CYAN)
            draw_text_centered(d, 1020, 372, 350, "Vector Ảnh  ↔  Vector Chữ\nGiống nhau → Nằm sát nhau!\nSo được cả Ảnh A ↔ Chữ B!", F(19, bold=True), WHITE, gap=8)
        return img

    beats.append(Beat(
        "Bước 1: Máy tính không hiểu ảnh hay chữ trực tiếp, nên ta dùng một thông dịch viên tên là CLIP. Nó biến cả ảnh chụp lẫn tiêu đề tiếng Việt thành dãy 512 con số nằm trong cùng một không gian. Nhờ vậy máy không chỉ so được ảnh với ảnh, mà còn so chéo được ảnh với chữ!",
        r_clip,
    ))

    # Beat 2: Step 2 — Laser scanner extracting 12 label-free quality cues!
    def r_scanner(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "BƯỚC 2: QUÉT 12 TÍN HIỆU 'KHÁM SỨC KHỎE' (KHÔNG CẦN NHÃN!)", F(23, bold=True), YELLOW)

        # Left: Banner pan with sweeping laser beam!
        px, py, pw, ph = paste_img_fit(img, assets["pan2_banner"], 95, 145, 360, 360, border=RED)
        # Laser line moving top -> bottom -> top
        scan_y = py + int(ph * (0.5 - 0.48 * math.cos(t * 2 * math.pi)))
        d.line((px - 10, scan_y, px + pw + 10, scan_y), fill=CYAN, width=5)
        d.line((px - 10, scan_y - 4, px + pw + 10, scan_y - 4), fill=WHITE, width=2)
        draw_badge(d, 115, 522, 320, 38, "Đang quét ảnh gốc...", fill=CYAN, fg=BG_DARK, sz=17)

        # Right: HUD alerts popping up sequentially
        alerts = [
            (0.12, "1. Soi dải viền 18% ảnh", "Màu đỏ/vàng bão hòa 81% → BẮT NGAY BANNER KM!", RED, RED_DARK),
            (0.36, "2. Đo độ nét Laplacian 2D", "Phát hiện ảnh mờ rung tay hoặc ảnh phẳng trắng trơn!", ORANGE, BG_CARD),
            (0.62, "3. Quét 6 dấu hiệu tiêu đề", "Đếm tỷ lệ từ khóa 'freeship, xả kho, giá rẻ' → BẮT SPAM SEO!", CYAN, BG_CARD),
        ]
        for t0, title, body, col, bg in alerts:
            p = ease_out(sub_t(t, t0, t0 + 0.18))
            if p > 0.02:
                idx = alerts.index((t0, title, body, col, bg))
                ax = int(lerp(1300, 520, p))
                ay = 148 + idx * 145
                draw_box(d, ax, ay, 690, 122, fill=bg, outline=col, lw=3, r=16)
                d.text((ax + 24, ay + 18), title, font=F(21, bold=True), fill=col)
                draw_text_left(d, ax + 24, ay + 54, 640, body, F(19), WHITE, gap=4)
        return img

    beats.append(Beat(
        "Bước 2 cực kỳ tinh tế: trước khi chấm điểm, máy tự quét 12 chỉ số sức khỏe trực tiếp từ ảnh và tiêu đề thô, hoàn toàn không cần biết trước nhãn. Thấy viền ảnh sặc sỡ là báo động dính banner, độ nét tụt là ảnh mờ, thấy nhiều chữ xả kho freeship là báo động spam SEO!",
        r_scanner,
    ))

    # Beat 3: Step 3a — LIVE ANIMATED QCA-Gate Bars (Banner hits -> Image drops 38 -> 17.4%)
    def r_gate_banner(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "BƯỚC 3: TRỌNG TÀI QCA-GATE — TỰ ĐỘNG NÉ ẢNH BỊ DÍNH BANNER!", F(23, bold=True), GREEN)
        banner_on = t > 0.25
        p_shift = ease_in_out(sub_t(t, 0.28, 0.72))
        g_img = lerp(38.1, 17.4, p_shift)
        g_txt = 100.0 - g_img

        draw_phone_card(
            img, 85, 130, 340, 455,
            "ẢNH ĐẦU VÀO",
            assets["pan2_banner"] if banner_on else assets["pan2"],
            "Chảo SUNHOUSE ST26B",
            accent=RED if banner_on else GREEN,
            status_pill=("BỊ DÁN BANNER KM!", RED) if banner_on else ("Ảnh sạch ban đầu", GREEN),
        )

        # Right live QCA-Gate panel
        draw_box(d, 475, 130, 730, 455, fill=BG_CARD, outline=GREEN, lw=3, r=22)
        draw_badge(d, 515, 155, 650, 48, "BẢNG TRỌNG SỐ THÍCH NGHI QCA-GATE (Tổng = 100%)", fill=BLUE, fg=WHITE, sz=19)
        draw_live_bar(d, 520, 265, 640, 48, g_img, "Trọng số tin nhánh ẢNH (g_img)", ORANGE)
        draw_live_bar(d, 520, 385, 640, 48, g_txt, "Trọng số tin nhánh CHỮ (g_txt)", CYAN)

        if p_shift > 0.65:
            draw_badge(d, 520, 485, 640, 66, "Tự hạ Ảnh còn 17,4% · Dồn 82,6% sang Chữ → ĐOÁN ĐÚNG!", fill=GREEN, fg=BG_DARK, sz=19)
        return img

    beats.append(Beat(
        "Và đây là phép màu ở Bước 3 — bộ cổng QCA-Gate! Bạn nhìn 2 thanh trọng số bên phải nha: hễ ảnh vừa bị dán banner khuyến mãi lên, trọng tài QCA-Gate lập tức kéo niềm tin vào ảnh tụt cái rụp từ 38 phần trăm xuống chỉ còn 17 phẩy 4 phần trăm, và dồn 82 phẩy 6 phần trăm sang đọc tiêu đề!",
        r_gate_banner,
    ))

    # Beat 4: Step 3b — LIVE ANIMATED QCA-Gate Bars (SEO Spam / Missing Text -> Image shoots to 91.7%!)
    def r_gate_spam(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "KHI TIÊU ĐỀ BỊ SPAM SEO / MẤT CHỮ — QCA-GATE ĐẢO CHIỀU NGAY!", F(23, bold=True), ORANGE)
        p1 = ease_in_out(sub_t(t, 0.15, 0.50))
        p2 = ease_in_out(sub_t(t, 0.55, 0.85))
        if t < 0.52:
            g_img = lerp(38.1, 71.0, p1)
            mode_txt = "Kịch bản: Tiêu đề bị SPAM SEO!"
            badge_txt = "Đẩy Ảnh lên 71,0% → Hơn Naive Fusion tới +30,02% F1!"
        else:
            g_img = lerp(71.0, 91.7, p2)
            mode_txt = "Kịch bản: MẤT TIÊU ĐỀ HOÀN TOÀN!"
            badge_txt = "Dồn 91,7% sang Ảnh → Vượt luôn cả mô hình thuần ảnh!"
        g_txt = 100.0 - g_img

        draw_box(d, 85, 130, 350, 455, fill=RED_DARK, outline=RED, lw=3, r=22)
        draw_badge(d, 105, 155, 310, 46, mode_txt, fill=RED, fg=WHITE, sz=17)
        if t < 0.52:
            draw_text_centered(d, 260, 260, 300, "\"XẢ KHO GIÁ RẺ\nFREESHIP XTRA\nHỎA TỐC SIÊU BỀN...\"", F(23, bold=True), YELLOW, gap=10)
        else:
            draw_text_centered(d, 260, 290, 300, "[ TIÊU ĐỀ TRỐNG ]\n(Không có chữ nào!)", F(24, bold=True), YELLOW, gap=10)
        draw_text_centered(d, 260, 470, 300, "Ông Giám khảo Chữ\nđang bị nhiễu nặng!", F(19), WHITE, gap=6)

        draw_box(d, 475, 130, 730, 455, fill=BG_CARD, outline=ORANGE, lw=3, r=22)
        draw_badge(d, 515, 155, 650, 48, "BẢNG TRỌNG SỐ THÍCH NGHI QCA-GATE", fill=ORANGE, fg=BG_DARK, sz=19)
        draw_live_bar(d, 520, 265, 640, 48, g_img, "Trọng số tin nhánh ẢNH (g_img)", ORANGE)
        draw_live_bar(d, 520, 385, 640, 48, g_txt, "Trọng số tin nhánh CHỮ (g_txt)", CYAN)
        if t > 0.38:
            draw_badge(d, 520, 485, 640, 66, badge_txt, fill=GREEN, fg=BG_DARK, sz=18)
        return img

    beats.append(Beat(
        "Ngược lại, khi tiêu đề bị nhồi toàn rác SEO, bạn xem thanh màu cam vọt thẳng lên 71 phần trăm — giúp mô hình thắng Naive Fusion tới hơn 30 phần trăm điểm F1! Thậm chí khi mất hẳn tiêu đề, QCA-Gate dồn tới gần 92 phần trăm sang nhìn ảnh!",
        r_gate_spam,
    ))

    # Beat 5: Cross-Modal Bridge animation!
    def r_bridge(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "CẦU NỐI CHÉO (CROSS-MODAL BRIDGE) — CỨU NGUY KHI MẤT KÊNH!", F(23, bold=True), PURPLE)
        p_arc = ease_out(sub_t(t, 0.25, 0.72))

        # Left Shop A (clean image + clean title)
        draw_box(d, 90, 145, 390, 175, fill=BG_CARD, outline=ORANGE, lw=3, r=16)
        paste_img_fit(img, assets["pan1"], 115, 160, 130, 145, border=None)
        draw_text_left(d, 265, 200, 195, "Ảnh Shop A\n(Sạch)", F(21, bold=True), ORANGE)

        draw_box(d, 90, 375, 390, 175, fill=GREEN_DARK, outline=GREEN, lw=3, r=16)
        draw_text_centered(d, 285, 415, 350, "Tiêu đề Shop A (Sạch):\n\"Chảo chống dính\nSUNHOUSE ST26B\"", F(21, bold=True), WHITE, gap=6)

        # Right Shop B (clean image + MISSING title!)
        draw_box(d, 800, 145, 390, 175, fill=GREEN_DARK, outline=GREEN, lw=3, r=16)
        paste_img_fit(img, assets["pan2"], 825, 160, 130, 145, border=None)
        draw_text_left(d, 975, 200, 195, "Ảnh Shop B\n(Sạch)", F(21, bold=True), GREEN)

        draw_box(d, 800, 375, 390, 175, fill=RED_DARK, outline=RED, lw=3, r=16)
        draw_text_centered(d, 995, 435, 350, "× MẤT TIÊU ĐỀ SHOP B!", F(24, bold=True), RED)

        # Diagonal Cross-Modal Bridge arrow from Title A -> Photo B!
        draw_arrow(d, 490, 440, 790, 240, color=YELLOW, width=7, progress=p_arc)
        if p_arc > 0.55:
            draw_badge(d, 495, 285, 290, 68, "CROSS-MODAL BRIDGE\nSo chéo Chữ A ↔ Ảnh B!", fill=YELLOW, fg=BG_DARK, sz=18)
        return img

    beats.append(Beat(
        "Nhưng vì sao mất tiêu đề mà NAM-PM còn thắng cả mô hình chuyên nhìn ảnh? Nhờ nhánh Cầu nối chéo! Khi Shop B bị mất tiêu đề, cầu nối sẽ kéo một đường thẳng so chéo tiêu đề sạch của Shop A với hình ảnh của Shop B. Đỉnh ở chỗ đó!",
        r_bridge,
    ))

    # Beat 6: Step 4 — Modality Dropout & NAM-Loss (anti-label-noise)
    def r_nam_loss(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1120, "BƯỚC 4: RÈN CHỊU ĐÒN (MODALITY DROPOUT) & CHỐNG NHÃN SAI (NAM-LOSS)", F(22, bold=True), CYAN)

        # Left box: Modality Dropout ratio bars
        draw_box(d, 70, 140, 535, 435, fill=BG_CARD, outline=CYAN, lw=3, r=20)
        draw_badge(d, 100, 165, 475, 44, "Lúc học: Cố tình 'thử lửa' mỗi batch!", fill=CYAN, fg=BG_DARK, sz=19)
        p_b = ease_out(sub_t(t, 0.0, 0.40))
        draw_live_bar(d, 105, 275, 465, 40, 44.0 * p_b, "Cặp sạch hoàn toàn", GREEN)
        draw_live_bar(d, 105, 375, 465, 40, 28.0 * p_b, "Cặp bị tiêm NHIỄU ẢNH thật", ORANGE)
        draw_live_bar(d, 105, 475, 465, 40, 28.0 * p_b, "Cặp bị tiêm NHIỄU CHỮ thật", PURPLE)

        # Right box: NAM-Loss warmup & downweighting noisy labels!
        draw_box(d, 655, 140, 555, 435, fill=BG_CARD, outline=RED, lw=3, r=20)
        draw_badge(d, 685, 165, 495, 44, "Chống 30% nhãn sai: NAM-Loss (SCE)", fill=RED, fg=WHITE, sz=19)
        p_w = ease_in_out(sub_t(t, 0.42, 0.85))
        wt = lerp(100.0, 15.0, p_w)
        draw_text_left(d, 690, 232, 485, "• Vòng 1 → 4 (Warmup): Học quy luật sạch trước\n• Từ vòng 4: Mẫu nào có sai số vọt bất thường\n  (nghi bị gán NHẦM nhãn) → Tự động hạ trọng số!", F(19), WHITE, gap=8)
        draw_live_bar(d, 690, 400, 485, 46, wt, "Trọng số của mẫu nghi bị gán sai nhãn", RED if wt < 50 else YELLOW)
        if p_w > 0.7:
            draw_text_centered(d, 932, 485, 480, "→ Hạ xuống còn 0,15: AI KHÔNG học vẹt cái sai!", F(20, bold=True), GREEN)
        return img

    beats.append(Beat(
        "Cuối cùng là Bước 4 khi huấn luyện: thứ nhất ta cố tình trộn 28 phần trăm ảnh nhiễu và 28 phần trăm chữ nhiễu thật vào lúc học để QCA-Gate tập quen sóng gió. Thứ hai, hàm lỗi NAM-Loss cho máy học cái đúng trong 4 vòng đầu, rồi tự hạ trọng số các mẫu nghi bị gán sai nhãn xuống còn 0 phẩy 15 để máy không học vẹt!",
        r_nam_loss,
    ))

    beats.append(_make_outro_beat(
        ep, top,
        "XONG TẬP 3: Bạn đã nắm trọn 4 mảnh ghép của NAM-PM!",
        "Xem tiếp TẬP 4 → Cách đọc biểu đồ & Cầm tay chỉ việc bấm Web Demo!",
        GREEN,
        "Gọn gàng chưa? Chỉ đúng 4 mảnh ghép: CLIP, 12 tín hiệu quét, Trọng tài QCA-Gate có cầu nối chéo, và NAM-Loss chống nhãn sai. Mở tiếp Tập 4 để biết cách đọc biểu đồ và bấm Web Demo nhé!",
    ))
    return beats


# ==============================================================================
# TẬP 4: CÁCH ĐỌC BIỂU ĐỒ KẾT QUẢ & CẦM TAY CHỈ VIỆC BẤM WEB DEMO
# ==============================================================================

def build_ep4(assets: Dict[str, Image.Image]) -> List[Beat]:
    ep = "TẬP 4 / 5"
    top = "Đọc biểu đồ như chuyên gia & Cầm tay chỉ việc bấm Web Demo"
    beats: List[Beat] = []

    beats.append(_make_intro_beat(
        ep, "TẬP 04 / 05",
        "Đọc hiểu kết quả thật &\nBấm Web Demo ghi điểm tuyệt đối!",
        "Biết chính xác chỉ tay vào đâu trên biểu đồ + 4 cú click chạy Demo Shopee/Lazada",
        PURPLE,
        "Chào bạn tới Tập 4! Lên thuyết trình, giảng viên thích nhất là thấy bạn chỉ thẳng vào biểu đồ giải thích rành mạch rồi bấm Demo chạy thật trước mặt thầy. Tập này sẽ hướng dẫn bạn từng chút một!",
    ))

    # Beat 1: Zero data leakage (removing 33 overlapping item_ids!)
    def r_leakage(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 78, 1120, "ĐIỂM 'ĂN TIỀN' ĐẦU TIÊN: CHỐNG RÒ RỈ DỮ LIỆU (0% DATA LEAKAGE)", F(23, bold=True), GREEN)
        p_clean = ease_in_out(sub_t(t, 0.35, 0.78))

        draw_box(d, 95, 165, 430, 340, fill=BG_CARD, outline=BLUE, lw=3, r=20)
        draw_badge(d, 130, 190, 360, 44, "TẬP ÔN (ABO Train)", fill=BLUE, fg=WHITE, sz=20)
        draw_text_centered(d, 310, 275, 360, "16.000 cặp\n(11.291 sản phẩm)", F(26, bold=True), WHITE, gap=8)

        draw_box(d, 755, 165, 430, 340, fill=BG_CARD, outline=CYAN, lw=3, r=20)
        draw_badge(d, 790, 190, 360, 44, "TẬP THI (ABO Test)", fill=CYAN, fg=BG_DARK, sz=20)
        draw_text_centered(d, 970, 275, 360, "7.812 cặp\n(3.906 sản phẩm)", F(26, bold=True), WHITE, gap=8)

        # Center 33 overlapping items swept downwards & replaced by green 0% shield!
        if p_clean < 0.85:
            ry = int(lerp(280, 560, p_clean))
            draw_box(d, 515, ry, 250, 115, fill=RED_DARK, outline=RED, lw=3, r=16)
            draw_text_centered(d, 640, ry + 20, 230, "33 MÃ TRÙNG\n(Lộ đề thi!)", F(21, bold=True), YELLOW, gap=4)
        if p_clean > 0.55:
            draw_badge(d, 505, 290, 270, 90, "ĐÃ XÓA SẠCH!\n0% RÒ RỈ", fill=GREEN, fg=BG_DARK, sz=22)
        return img

    beats.append(Beat(
        "Trước khi khoe điểm số, có 1 chi tiết làm thầy rất nể: khi kiểm tra bộ dữ liệu gốc Amazon ABO, code của nhóm phát hiện 33 sản phẩm bị trùng lặp giữa tập ôn Train và tập thi Test. Nhóm đã xóa sạch 33 mã trùng này để bảo đảm điểm số thật 100 phần trăm, không hề lộ đề!",
        r_leakage,
    ))

    # Beat 2: Spotlight on fig4 (Input Noise 0-50%)
    def r_spot_fig4(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 72, 1100, "BIỂU ĐỒ 1: KHI NHIỄU TĂNG 0% → 50%, ĐƯỜNG XANH NAM-PM VẪN ĐI NGANG!", F(22, bold=True), GREEN)
        px, py, pw, ph = paste_img_fit(img, assets["fig4"], 60, 120, 1160, 470, border=CYAN)
        # Animated spotlight moving to right panel (50% mixed noise)
        sx = int(lerp(px + int(pw * 0.68), px + int(pw * 0.72), ease_out(sub_t(t, 0.1, 0.5))))
        draw_spotlight_overlay(
            img,
            (sx, py + int(ph * 0.16), px + int(pw * 0.98), py + int(ph * 0.52)),
            "NAM-PM = 0,9458  (Hơn Naive +6,23%!)",
            color=YELLOW,
            pulse=t * 3.0,
        )
        return img

    beats.append(Beat(
        "Lên biểu đồ đầu tiên, bạn chỉ thẳng vào đường màu xanh lá đậm ở trên cùng: khi tỷ lệ nhiễu tăng tới 50 phần trăm, các đường đỏ tím của mô hình cũ đều cắm đầu đi xuống, riêng NAM-PM vẫn giữ 0 phẩy 9458 điểm F1, hơn Naive Fusion tới 6 phẩy 23 phần trăm!",
        r_spot_fig4,
    ))

    # Beat 3: Spotlight sweeping across fig5 (QCA-Gate signature chart!)
    def r_spot_fig5(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 72, 1100, "BIỂU ĐỒ ĐINH: NHÌN TẬN MẮT QCA-GATE TỰ ĐỔI TRỌNG SỐ!", F(22, bold=True), ORANGE)
        px, py, pw, ph = paste_img_fit(img, assets["fig5"], 110, 115, 1060, 485, border=GREEN)
        if t < 0.48:
            # Highlight Banner KM column (left-mid orange 17.4%)
            box = (px + int(pw * 0.25), py + int(ph * 0.52), px + int(pw * 0.36), py + int(ph * 0.92))
            lbl = "Banner KM: Ảnh hạ còn 17,4%!"
            col = CYAN
        else:
            # Highlight Spam SEO + Missing text columns (right side 71% -> 91.7%)
            box = (px + int(pw * 0.73), py + int(ph * 0.12), px + int(pw * 0.94), py + int(ph * 0.92))
            lbl = "Spam SEO (+30% F1!) · Ảnh vọt 71%–92%!"
            col = YELLOW
        draw_spotlight_overlay(img, box, lbl, color=col, pulse=t * 3.0)
        return img

    beats.append(Beat(
        "Biểu đồ thứ hai là biểu đồ đinh nhất cả bài: chỉ vào cột Banner khuyến mãi, trọng số ảnh màu cam tự hạ còn 17 phẩy 4 phần trăm. Rồi kéo tay sang 2 cột cuối cùng bên phải: khi gặp Spam SEO hay mất chữ, cột cam vọt thẳng lên 71 đến 92 phần trăm, giúp F1 hơn cách cũ tới hơn 30 phần trăm!",
        r_spot_fig5,
    ))

    # Beat 4: Lazada VN 2024 Zero-Shot (Naive collapse vs NAM-PM!)
    def r_lazada_vn(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 72, 1100, "BIỂU ĐỒ 3: THỬ THẲNG TRÊN 200 SẢN PHẨM THẬT LAZADA VIỆT NAM 2024!", F(22, bold=True), CYAN)
        paste_img_fit(img, assets["fig9"], 55, 122, 740, 470, border=BLUE)

        p_g = ease_out(sub_t(t, 0.15, 0.72))
        draw_box(d, 825, 125, 405, 465, fill=BG_CARD, outline=GREEN, lw=3, r=20)
        draw_badge(d, 850, 150, 355, 44, "SO SÁNH ROC-AUC (ZERO-SHOT)", fill=BLUE, fg=WHITE, sz=17)
        draw_live_bar(d, 855, 260, 345, 42, 45.9 * p_g, "Naive Fusion (Sụp đổ!)", RED)
        draw_live_bar(d, 855, 370, 345, 42, 91.0 * p_g, "NAM-PM (Giữ vững!)", GREEN)
        if p_g > 0.65:
            draw_badge(d, 855, 455, 345, 96, "Spam SEO tiếng Việt:\n+10,72% F1!\nKhông cần học lại!", fill=GREEN_DARK, fg=GREEN, sz=19)
        return img

    beats.append(Beat(
        "Cuối cùng là kết quả rất ấn tượng cho sàn Việt Nam: đem mô hình thử thẳng trên 200 sản phẩm thật Lazada Việt Nam 2024 mà không cần học lại. Naive Fusion bị sụp xuống AUC chỉ 0 phẩy 45 ngang tung đồng xu, còn NAM-PM giữ vững 0 phẩy 91 và vượt hơn 10 phẩy 7 phần trăm khi gặp spam tiếng Việt!",
        r_lazada_vn,
    ))

    # Beat 5: Live Demo Walkthrough Part 1 (Animated cursor over real Gradio screenshot!)
    def r_demo_walk1(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 68, 1120, "CẦM TAY CHỈ VIỆC BẤM WEB DEMO (Mo_Demo_Nhom14.bat)", F(22, bold=True), YELLOW)
        px, py, pw, ph = paste_img_fit(img, assets["demo"], 65, 108, 1150, 495, border=CYAN)

        # Step 1: Select dropdown "Banner khuyến mãi" -> Step 2: Click orange "Chạy đối khớp sản phẩm"
        if t < 0.50:
            box = (px + int(pw * 0.03), py + int(ph * 0.35), px + int(pw * 0.48), py + int(ph * 0.45))
            draw_spotlight_overlay(img, box, "1. Chọn nhiễu: Banner Shopee/LazMall", color=YELLOW, pulse=t * 3)
            cx = lerp(px + 900, px + int(pw * 0.25), ease_in_out(sub_t(t, 0.0, 0.35)))
            cy = lerp(py + 420, py + int(ph * 0.40), ease_in_out(sub_t(t, 0.0, 0.35)))
            clk = sub_t(t, 0.35, 0.46)
        else:
            box = (px + int(pw * 0.03), py + int(ph * 0.46), px + int(pw * 0.96), py + int(ph * 0.53))
            draw_spotlight_overlay(img, box, "2. Bấm nút cam: Chạy đối khớp sản phẩm!", color=GREEN, pulse=t * 3)
            cx = lerp(px + int(pw * 0.25), px + int(pw * 0.50), ease_in_out(sub_t(t, 0.50, 0.78)))
            cy = lerp(py + int(ph * 0.40), py + int(ph * 0.49), ease_in_out(sub_t(t, 0.50, 0.78)))
            clk = sub_t(t, 0.78, 0.90)
        draw_cursor(d, cx, cy, clicking=clk)
        return img

    beats.append(Beat(
        "Còn lúc chạy Demo trước thầy, bạn nhấp đúp file Mo Demo Nhom14 chấm bat. Lên giao diện này, bạn bấm chọn sẵn mẫu chảo SUNHOUSE, chọn nhiễu ảnh B là Banner khuyến mãi Shopee LazMall, rồi bấm nút màu cam Chạy đối khớp sản phẩm!",
        r_demo_walk1,
    ))

    # Beat 6: Live Demo Walkthrough Part 2 (Spotlight Result & QCA-Gate)
    def r_demo_walk2(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 68, 1120, "CHỈ CHO THẦY XEM KẾT QUẢ KHỚP 99,9% & THANH QCA-GATE TỰ NHẢY!", F(22, bold=True), GREEN)
        px, py, pw, ph = paste_img_fit(img, assets["demo"], 65, 108, 1150, 495, border=GREEN)

        if t < 0.50:
            box = (px + int(pw * 0.33), py + int(ph * 0.55), px + int(pw * 0.65), py + int(ph * 0.96))
            draw_spotlight_overlay(img, box, "3. Chỉ thầy xem: NAM-PM báo KHỚP 99,9%!", color=GREEN, pulse=t * 3)
        else:
            box = (px + int(pw * 0.66), py + int(ph * 0.55), px + int(pw * 0.97), py + int(ph * 0.96))
            draw_spotlight_overlay(img, box, "4. Đổi sang Mất ảnh / Spam SEO → Thanh này TỰ NHẢY!", color=YELLOW, pulse=t * 3)
        return img

    beats.append(Beat(
        "Lập tức bên trái hiện ảnh chảo đã bị dán banner đỏ vàng, ở giữa NAM-PM vẫn báo KHỚP 99 phẩy 9 phần trăm! Sau đó bạn đổi nhanh sang Mất ảnh rồi sang Spam SEO tiếng Việt để thầy nhìn tận mắt thanh trọng số QCA-Gate bên phải tự đảo chiều — bảo đảm ăn điểm tuyệt đối!",
        r_demo_walk2,
    ))

    beats.append(_make_outro_beat(
        ep, top,
        "XONG TẬP 4: Bạn đã biết đọc biểu đồ & chạy Demo mượt mà!",
        "Xem tập cuối TẬP 5 → Học gì trong 3 ngày & Cách đáp 5 câu hỏi khó!",
        PURPLE,
        "Rất trực quan phải không? Giờ chỉ còn Tập 5 cuối cùng: học đúng 6 từ khóa trong 3 ngày và thuộc 5 câu trả lời cho các câu thầy hay hỏi vặn nhất. Mở tiếp Tập 5 nhé!",
    ))
    return beats


# ==============================================================================
# TẬP 5: HỌC GÌ TRONG 3 NGÀY & BÍ KÍP TRẢ LỜI 5 CÂU HỎI KHÓ CỦA THẦY
# ==============================================================================

def build_ep5() -> List[Beat]:
    ep = "TẬP 5 / 5"
    top = "Lộ trình học 3 ngày & Cách trả lời 5 câu hỏi khó của thầy"
    beats: List[Beat] = []

    beats.append(_make_intro_beat(
        ep, "TẬP 05 / 05",
        "Học gì trong 3 ngày &\nBí kíp trả lời phản biện!",
        "6 từ khóa bình dân + 5 câu hỏi thầy hay vặn nhất + Checklist ngày bảo vệ",
        CYAN,
        "Chào mừng bạn tới Tập 5 — tập cuối cùng! Bây giờ bạn đã hiểu bản chất đồ án rồi, tập này sẽ chỉ rõ bạn cần ôn đúng những gì để bước vào phòng bảo vệ cực kỳ bình tĩnh và tự tin!",
    ))

    # Beat 1: Flashcards Group 1 (3 core ML terms popping in cleanly 1 by 1)
    def r_terms1(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1100, "3 TỪ KHÓA HỌC MÁY PHẢI HIỂU (PHẦN 1/2)", F(25, bold=True), CYAN)
        cards = [
            (0.00, "1. Embedding", "Dãy 512 con số", "Biến ảnh hoặc chữ thành 512 con số để máy tính đo độ giống nhau", CYAN),
            (0.32, "2. F1-score", "Điểm 0 → 1", "Điểm cân bằng giữa 'đoán đúng' và 'không bỏ sót'. Càng gần 1 càng giỏi!", GREEN),
            (0.64, "3. ROC-AUC", "Điểm 0,5 → 1", "Khả năng tách cặp khớp lên trên cặp khác. 0,5 là đoán bừa, >0,9 là xuất sắc!", ORANGE),
        ]
        for idx, (t0, title, pill, desc, col) in enumerate(cards):
            p = ease_out(sub_t(t, t0, t0 + 0.22))
            if p > 0.02:
                cx = 65 + idx * 395
                cy = int(lerp(660, 155, p))
                draw_box(d, cx, cy, 365, 415, fill=BG_CARD, outline=col, lw=3, r=22)
                draw_badge(d, cx + 25, cy + 25, 315, 48, title, fill=col, fg=BG_DARK, sz=22)
                draw_badge(d, cx + 65, cy + 100, 235, 42, pill, fill=BG_CARD2, fg=YELLOW, sz=19)
                draw_text_centered(d, cx + 182, cy + 185, 315, desc, F(22), WHITE, gap=10)
        return img

    beats.append(Beat(
        "Bạn chỉ cần nắm đúng 6 từ khóa này thôi! Nhóm đầu gồm 3 từ: Embedding là biến ảnh chữ thành 512 con số; F1-score là điểm cân bằng giữa đoán đúng và không bỏ sót; còn ROC-AUC là khả năng tách cặp khớp ra khỏi cặp khác, 0 phẩy 5 là đoán bừa còn trên 0 phẩy 9 là rất giỏi!",
        r_terms1,
    ))

    # Beat 2: Flashcards Group 2
    def r_terms2(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1100, "3 TỪ KHÓA HỌC MÁY PHẢI HIỂU (PHẦN 2/2)", F(25, bold=True), YELLOW)
        cards = [
            (0.00, "4. Data Leakage", "Lỗi lộ đề thi", "Sản phẩm thi bị lẫn vào tập học → điểm ảo. Nhóm đã xóa 33 mã trùng!", RED),
            (0.32, "5. Ablation", "Thử tắt linh kiện", "Tắt từng phần (tắt SCE, tắt QCA-Gate) để chứng minh phần nào cũng có ích!", PURPLE),
            (0.64, "6. Zero-Shot", "Không cần học lại", "Lấy AI học tiếng Anh đem chạy thẳng trên Lazada tiếng Việt vẫn ngon!", GREEN),
        ]
        for idx, (t0, title, pill, desc, col) in enumerate(cards):
            p = ease_out(sub_t(t, t0, t0 + 0.22))
            if p > 0.02:
                cx = 65 + idx * 395
                cy = int(lerp(660, 155, p))
                draw_box(d, cx, cy, 365, 415, fill=BG_CARD, outline=col, lw=3, r=22)
                draw_badge(d, cx + 25, cy + 25, 315, 48, title, fill=col, fg=BG_DARK, sz=22)
                draw_badge(d, cx + 55, cy + 100, 255, 42, pill, fill=BG_CARD2, fg=YELLOW, sz=19)
                draw_text_centered(d, cx + 182, cy + 185, 315, desc, F(22), WHITE, gap=10)
        return img

    beats.append(Beat(
        "3 từ tiếp theo cực hay dùng lúc trả lời thầy: Data Leakage là lỗi lộ đề thi, nhóm đã loại 33 mã trùng để đạt 0 phần trăm; Ablation là thử tắt từng linh kiện để chứng minh linh kiện nào cũng có ích; còn Zero-Shot là đem test thẳng lên Lazada Việt Nam mà không cần học lại!",
        r_terms2,
    ))

    # Helper for animated Teacher <-> Student Q&A chat screen
    def _make_qa_beat(q_num: str, q_txt: str, a_txt: str, tip: str, caption: str) -> Beat:
        def render(t: float) -> Image.Image:
            img, d = new_canvas(ep, top)
            draw_text_centered(d, W // 2, 74, 1120, f"PHẢN BIỆN TỦ {q_num} — CÁCH ĐÁP BÌNH TĨNH & GHI ĐIỂM", F(23, bold=True), YELLOW)
            p_q = ease_out(sub_t(t, 0.0, 0.28))
            p_a = ease_out(sub_t(t, 0.32, 0.65))
            p_t = ease_out(sub_t(t, 0.70, 0.92))

            # Left: Teacher Question Bubble
            qx = int(lerp(-700, 75, p_q))
            draw_box(d, qx, 138, 860, 145, fill=RED_DARK, outline=ORANGE, lw=3, r=22)
            draw_badge(d, qx + 22, 152, 210, 34, "THẦY HỎI:", fill=ORANGE, fg=BG_DARK, sz=17)
            draw_text_left(d, qx + 26, 198, 800, q_txt, F(22, bold=True), WHITE, gap=6)

            # Right: Student Answer Bubble
            if p_a > 0.02:
                ax = int(lerp(1320, 245, p_a))
                draw_box(d, ax, 310, 960, 185, fill=GREEN_DARK, outline=GREEN, lw=3, r=22)
                draw_badge(d, ax + 24, 324, 240, 34, "BẠN TRẢ LỜI:", fill=GREEN, fg=BG_DARK, sz=17)
                draw_text_left(d, ax + 28, 370, 900, a_txt, F(21, bold=False), WHITE, gap=7)

            if p_t > 0.05:
                draw_badge(d, 190, 528, 900, 50, f"CHỐT Ý: {tip}", fill=BLUE, fg=WHITE, sz=19)
            return img
        return Beat(caption=caption, render_fn=render)

    beats.append(_make_qa_beat(
        "CÂU 1 / 4",
        "\"Tại sao trên tập sạch, TF-IDF cổ điển đạt tới 0,9901 cao hơn cả NAM-PM (0,9643)? Vậy cần gì học sâu?\"",
        "\"Dạ thưa thầy, trên tập ABO sạch tiêu đề phải bị cắt nguyên cụm từ giống y hệt nên TF-IDF có lợi thế. Nhưng ra Shopee bị spam SEO, sai chính tả hoặc thiếu tiêu đề thì TF-IDF gãy hoàn toàn — còn NAM-PM kết hợp ảnh + ngữ nghĩa vẫn giữ F1 tới 0,8925 ạ!\"",
        "TF-IDF chỉ thắng khi chữ sạch & trùng y hệt — thực tế Shopee toàn nhiễu!",
        "Câu phản biện số 1 thầy rất dễ hỏi: Sao TF-IDF tập sạch đạt 0 phẩy 99 cao hơn NAM-PM? Bạn cứ bình tĩnh đáp: Do tập ABO sạch cắt nguyên cụm từ giống y hệt nên TF-IDF lợi thế; còn ngoài Shopee gặp spam SEO hay mất tiêu đề thì TF-IDF gãy ngay, trong khi NAM-PM vẫn giữ 0 phẩy 89!",
    ))

    beats.append(_make_qa_beat(
        "CÂU 2 / 4",
        "\"Làm sao chứng minh NAM-PM thắng là nhờ kiến trúc QCA-Gate, chứ không phải chỉ nhờ có thêm dữ liệu nhiễu?\"",
        "\"Dạ nhóm em đã huấn luyện riêng mô hình đối chứng M4b (Naive + NoiseAug) với đúng 28% ảnh nhiễu + 28% chữ nhiễu y hệt NAM-PM. Kết quả NAM-PM vẫn thắng +3,52% ở 50% nhiễu hỗn hợp và thắng tới +9,13% khi thiếu tiêu đề ạ!\"",
        "Đã có đối chứng công bằng M4b_Naive_Fusion_NoiseAug → Chứng minh 100%!",
        "Câu số 2: Làm sao biết thắng nhờ QCA-Gate chứ không chỉ nhờ thêm dữ liệu nhiễu? Bạn trả lời gọn gàng: Nhóm đã chạy mô hình đối chứng M4b với cùng y hệt tỷ lệ dữ liệu nhiễu, nhưng NAM-PM vẫn thắng từ 3 phẩy 5 đến hơn 9 phần trăm!",
    ))

    beats.append(_make_qa_beat(
        "CÂU 3 / 4",
        "\"Mô hình của nhóm có điểm yếu nào không? Nếu gặp ca lỗi thì hướng khắc phục là gì?\"",
        "\"Dạ nhóm em phân tích trung thực ở Case 4: combo 3 chai dầu xả với 1 chai lẻ bị nhầm vì bao bì giống hệt nhau. Hướng khắc phục là bổ sung nhánh OCR đọc chữ số đóng gói trên bao bì và thuộc tính bảng như dung tích, giá bán ạ!\"",
        "Thẳng thắn nhận hạn chế + nêu đúng giải pháp OCR = Cực kỳ ghi điểm!",
        "Câu số 3: Mô hình có điểm yếu nào không? Đừng bao giờ nói mô hình em hoàn hảo nhé! Hãy chỉ thẳng Case 4 combo 3 chai dầu xả so với 1 chai lẻ, và nói hướng khắc phục là ghép thêm OCR đọc số lượng đóng gói — thầy sẽ đánh giá cực cao!",
    ))

    beats.append(_make_qa_beat(
        "CÂU 4 / 4",
        "\"Triệu sản phẩm trên Shopee thì mô hình chạy có kịp thời gian thực không?\"",
        "\"Dạ hoàn toàn kịp theo kiến trúc 2 tầng công nghiệp: Tầng 1 dùng FAISS lọc Top-20 ứng viên gần nhất trong vài mili-giây; Tầng 2 chạy NAM-PM chỉ tốn 0,007 mili-giây mỗi cặp — tổng chưa tới 1 phần trăm giây ạ!\"",
        "FAISS (Truy hồi nhanh) + NAM-PM (0,007 ms/cặp) = Chạy mượt triệu SP!",
        "Câu số 4: Chạy triệu sản phẩm ngoài Shopee có kịp không? Bạn đáp ngay: Dùng kiến trúc 2 tầng — Tầng 1 dùng FAISS lọc nhanh Top 20 sản phẩm giống nhất, Tầng 2 chạy NAM-PM chỉ tốn 0 phẩy 007 mili giây mỗi cặp, siêu nhanh!",
    ))

    # Beat 7: Clean 3-Day Study Calendar
    def r_calendar(t: float) -> Image.Image:
        img, d = new_canvas(ep, top)
        draw_text_centered(d, W // 2, 76, 1100, "LỊCH ÔN TẬP NHẸ NHÀNG TRONG 3 NGÀY (TỔNG CHỈ 5 TIẾNG!)", F(24, bold=True), GREEN)
        days = [
            (0.00, "NGÀY 1 · 2 giờ", "Hiểu bản chất", "Xem lại 5 video ngắn này\n+ Nhớ 6 từ khóa\n+ 5 con số vàng", BLUE),
            (0.30, "NGÀY 2 · 2 giờ", "Tập nói & Demo", "Đọc Notes dưới 17 Slide\n+ Tự bấm Mo_Demo_Nhom14.bat\n3 lần cho quen tay", GREEN),
            (0.60, "NGÀY 3 · 1 giờ", "Chốt phản biện", "Ôn kỹ 4 câu Q&A vừa học\n+ Chia slide với 3 bạn\n+ Sạc đầy pin laptop!", ORANGE),
        ]
        for idx, (t0, d_lbl, hd, body, col) in enumerate(days):
            p = ease_out(sub_t(t, t0, t0 + 0.25))
            if p > 0.02:
                x = 65 + idx * 395
                y = int(lerp(660, 155, p))
                draw_box(d, x, y, 365, 420, fill=BG_CARD, outline=col, lw=3, r=22)
                draw_badge(d, x + 25, y + 25, 315, 48, d_lbl, fill=col, fg=BG_DARK, sz=22)
                draw_text_centered(d, x + 182, y + 102, 320, hd, F(25, bold=True), WHITE)
                draw_text_centered(d, x + 182, y + 165, 315, body, F(21), MUTED if idx == 0 else WHITE, gap=12)
        return img

    beats.append(Beat(
        "Chốt lại lịch ôn siêu nhẹ trong 3 ngày: Ngày 1 xem lại chuỗi 5 video ngắn này và nhớ 6 từ khóa. Ngày 2 mở PowerPoint đọc lời giảng trong phần Notes bên dưới mỗi slide và bấm thử Demo 3 lần. Ngày 3 ôn lại 4 câu hỏi phản biện vừa rồi là tự tin 100 phần trăm!",
        r_calendar,
    ))

    beats.append(_make_outro_beat(
        ep, top,
        "HOÀN THÀNH TRỌN BỘ 5 TẬP HƯỚNG DẪN ĐỒ ÁN NHÓM 14!",
        "Mở kèm Huong_dan_Tu_A_den_Z_Cho_Nguoi_Moi.docx · Chúc bạn bảo vệ đạt điểm A+!",
        GREEN,
        "Chúc mừng bạn đã đi hết cả 5 tập! Giờ bạn không còn mơ hồ chút nào nữa rồi: từ LaTeX, bản đồ file, bản chất AI NAM-PM, cách bấm Demo cho tới cách đáp câu hỏi khó của thầy. Chúc bạn và Nhóm 14 bảo vệ thật rực rỡ nhé!",
    ))
    return beats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    assets = _load_assets()
    plan = {
        1: ("ep01", "TẬP 1 / 5", "LaTeX là gì & Overleaf", "Tap_01_LaTeX_Va_Cach_Dung_Overleaf.mp4", lambda: build_ep1()),
        2: ("ep02", "TẬP 2 / 5", "Bài toán Shopee & 4 Nhiễu", "Tap_02_Bai_Toan_Shopee_Va_4_Loai_Nhieu.mp4", lambda: build_ep2(assets)),
        3: ("ep03", "TẬP 3 / 5", "Giải mã AI NAM-PM", "Tap_03_Giai_Ma_AI_NAM_PM_Sieu_De_Hieu.mp4", lambda: build_ep3(assets)),
        4: ("ep04", "TẬP 4 / 5", "Đọc Biểu đồ & Chạy Demo", "Tap_04_Doc_Bieu_Do_Va_Bam_Web_Demo.mp4", lambda: build_ep4(assets)),
        5: ("ep05", "TẬP 5 / 5", "Ôn thi 3 Ngày & Q&A", "Tap_05_Hoc_Gi_Trong_3_Ngay_Va_Tra_Loi_Thay.mp4", lambda: build_ep5()),
    }

    for ep_num in args.episodes:
        ep_id, ep_tag, topic, fname, builder = plan[ep_num]
        out_path = SERIES_DIR / fname
        print(f"[Series] Building {fname} ...", flush=True)
        beats = builder()
        dur = compile_episode(ep_id, ep_tag, topic, beats, out_path, CACHE_DIR, PREVIEW_DIR)
        mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[Series] DONE {fname} | {int(dur//60)}m {int(dur%60):02d}s | {mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
