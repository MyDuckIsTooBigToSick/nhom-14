"""24fps YouTube-style Motion Graphics & Vietnamese Audio Engine (1280x720 HD).

Pipes animated RGB frames directly into ffmpeg (H.264 + AAC) with:
- Smooth easing / pop-in / sliding / cursor / laser-scan / live gauge animations
- Modern YouTube dark-slate aesthetic (feels like a real YouTube explainer, NOT slides!)
- Subtle warm lo-fi chord music bed mixed softly (-26 dB) under crisp Vietnamese voiceover
- Auto-synced bottom subtitle strip + chapter progress bar
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import imageio_ffmpeg
import numpy as np
from gtts import gTTS
from mutagen.mp3 import MP3
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 24
ATEMPO = 1.12

# Modern YouTube Tech Dark Palette (crisp, high-contrast, non-PowerPoint look)
BG_DARK = (13, 19, 33)        # Deep midnight slate
BG_CARD = (23, 33, 54)        # Elevated dark card
BG_CARD2 = (30, 44, 70)       # Highlight card
BORDER_SOFT = (52, 70, 102)
CYAN = (56, 189, 248)         # Bright tech cyan
BLUE = (59, 130, 246)         # Vivid blue
GREEN = (34, 197, 94)         # Vibrant emerald
GREEN_DARK = (18, 72, 46)
ORANGE = (251, 146, 60)       # Warm amber/orange
RED = (248, 113, 113)         # Coral red
RED_DARK = (85, 28, 34)
PURPLE = (167, 139, 250)      # Soft violet
WHITE = (248, 250, 252)
MUTED = (158, 173, 198)
YELLOW = (250, 204, 21)

FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_B = r"C:\Windows\Fonts\consolab.ttf"

_FONT_CACHE: dict[Tuple[int, bool, bool], ImageFont.FreeTypeFont] = {}


def F(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        if mono:
            path = FONT_MONO_B if bold else FONT_MONO
        else:
            path = FONT_BOLD if bold else FONT_REG
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# ==============================================================================
# EASING & INTERPOLATION HELPERS
# ==============================================================================

def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def sub_t(t: float, t0: float, t1: float) -> float:
    """Map global beat progress t in [0,1] into local [0,1] over [t0, t1]."""
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return clamp01((t - t0) / (t1 - t0))


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp01(t)
    return 3 * t * t - 2 * t * t * t


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp01(t)
    return (int(lerp(c1[0], c2[0], t)), int(lerp(c1[1], c2[1], t)), int(lerp(c1[2], c2[2], t)))


# ==============================================================================
# DRAWING PRIMITIVES
# ==============================================================================

def new_canvas(ep_tag: str, topic_title: str) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    # Subtle top bar
    draw.rectangle((0, 0, W, 56), fill=(10, 15, 27))
    draw.line((0, 56, W, 56), fill=BORDER_SOFT, width=1)
    # Episode badge
    draw.rounded_rectangle((24, 12, 142, 44), radius=10, fill=BLUE)
    ft = F(16, bold=True)
    tw = draw.textlength(ep_tag, font=ft)
    draw.text((24 + (118 - tw) / 2, 17), ep_tag, font=ft, fill=WHITE)
    # Topic title (always single line in top bar)
    clean_topic = topic_title.replace("\n", " ")
    draw.text((158, 15), clean_topic, font=F(20, bold=True), fill=WHITE)
    # Right channel watermark
    wm = "NAM-PM · NHÓM 14 ICTU"
    fw = F(14, bold=True)
    draw.text((W - draw.textlength(wm, font=fw) - 24, 19), wm, font=fw, fill=MUTED)
    return img, draw


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    out: List[str] = []
    for para in text.split("\n"):
        words = para.split()
        if not words:
            out.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            if draw.textlength(cur + " " + w, font=fnt) <= max_w:
                cur += " " + w
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def draw_text_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    max_w: int,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    gap: int = 6,
) -> float:
    lines = wrap(draw, text, fnt, max_w)
    bb = fnt.getbbox("Ag")
    lh = (bb[3] - bb[1]) + gap
    cy = y
    for ln in lines:
        tw = draw.textlength(ln, font=fnt)
        draw.text((cx - tw / 2, cy), ln, font=fnt, fill=fill)
        cy += lh
    return cy


def draw_text_left(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    max_w: int,
    text: str,
    fnt: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
    gap: int = 6,
) -> float:
    lines = wrap(draw, text, fnt, max_w)
    bb = fnt.getbbox("Ag")
    lh = (bb[3] - bb[1]) + gap
    cy = y
    for ln in lines:
        draw.text((x, cy), ln, font=fnt, fill=fill)
        cy += lh
    return cy


def draw_box(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Tuple[int, int, int] = BG_CARD,
    outline: Tuple[int, int, int] | None = BORDER_SOFT,
    lw: int = 2,
    r: int = 16,
) -> None:
    draw.rounded_rectangle((int(x), int(y), int(x + w), int(y + h)), radius=r, fill=fill, outline=outline, width=lw if outline else 0)


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: Tuple[int, int, int],
    fg: Tuple[int, int, int] = WHITE,
    sz: int = 18,
) -> None:
    draw_box(draw, x, y, w, h, fill=fill, outline=None, r=12)
    f = F(sz, bold=True)
    lines = text.split("\n")
    bb = f.getbbox("Ag")
    lh = (bb[3] - bb[1]) + 6
    total_h = len(lines) * lh - 6
    cy = y + (h - total_h) / 2 - 1
    for ln in lines:
        tw = draw.textlength(ln, font=f)
        draw.text((x + (w - tw) / 2, cy), ln, font=f, fill=fg)
        cy += lh


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: Tuple[int, int, int] = CYAN,
    width: int = 4,
    progress: float = 1.0,
) -> None:
    p = clamp01(progress)
    if p <= 0.01:
        return
    ex = lerp(x1, x2, p)
    ey = lerp(y1, y2, p)
    draw.line((int(x1), int(y1), int(ex), int(ey)), fill=color, width=width)
    if p > 0.25:
        ang = math.atan2(y2 - y1, x2 - x1)
        head = 13
        p1 = (ex - head * math.cos(ang - 0.45), ey - head * math.sin(ang - 0.45))
        p2 = (ex - head * math.cos(ang + 0.45), ey - head * math.sin(ang + 0.45))
        draw.polygon([(ex, ey), p1, p2], fill=color)


def draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float, clicking: float = 0.0) -> None:
    """Draw a crisp YouTube tutorial pointer cursor with optional click ripple."""
    if clicking > 0.0:
        rad = int(10 + 26 * clicking)
        col = blend_color(YELLOW, BG_DARK, clicking)
        draw.ellipse((x - rad, y - rad, x + rad, y + rad), outline=col, width=3)
    pts = [
        (x, y),
        (x, y + 26),
        (x + 7, y + 20),
        (x + 12, y + 30),
        (x + 17, y + 28),
        (x + 12, y + 18),
        (x + 20, y + 18),
    ]
    draw.polygon(pts, fill=WHITE, outline=(15, 23, 42))
    draw.line(pts + [pts[0]], fill=(15, 23, 42), width=2)


def draw_live_bar(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    pct: float,
    label: str,
    color: Tuple[int, int, int],
) -> None:
    pct = max(0.0, min(100.0, pct))
    draw.text((x, y - 30), label, font=F(19, bold=True), fill=WHITE)
    val_txt = f"{pct:.1f}%"
    fv = F(22, bold=True)
    draw.text((x + w - draw.textlength(val_txt, font=fv), y - 33), val_txt, font=fv, fill=color)
    draw_box(draw, x, y, w, h, fill=(20, 29, 48), outline=BORDER_SOFT, lw=2, r=12)
    fw = max(12, int((w - 8) * pct / 100.0))
    draw.rounded_rectangle((int(x + 4), int(y + 4), int(x + 4 + fw), int(y + h - 4)), radius=8, fill=color)


def paste_img_fit(
    canvas: Image.Image,
    im_rgb: Image.Image,
    x: int,
    y: int,
    max_w: int,
    max_h: int,
    border: Tuple[int, int, int] | None = BORDER_SOFT,
) -> Tuple[int, int, int, int]:
    iw, ih = im_rgb.size
    ratio = iw / ih
    nw, nh = max_w, int(max_w / ratio)
    if nh > max_h:
        nh = max_h
        nw = int(max_h * ratio)
    res = im_rgb.resize((max(1, nw), max(1, nh)), Image.Resampling.LANCZOS)
    px = x + (max_w - nw) // 2
    py = y + (max_h - nh) // 2
    if border is not None:
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle((px - 4, py - 4, px + nw + 4, py + nh + 4), radius=10, fill=WHITE, outline=border, width=3)
    canvas.paste(res, (px, py))
    return (px, py, nw, nh)


def draw_phone_card(
    canvas: Image.Image,
    x: float,
    y: float,
    w: float,
    h: float,
    shop_label: str,
    photo: Image.Image,
    title: str,
    accent: Tuple[int, int, int] = ORANGE,
    status_pill: Tuple[str, Tuple[int, int, int]] | None = None,
) -> None:
    d = ImageDraw.Draw(canvas)
    draw_box(d, x, y, w, h, fill=BG_CARD, outline=accent, lw=3, r=22)
    # Phone top pill bar
    draw_badge(d, x + 16, y + 14, w - 32, 34, shop_label, fill=accent, fg=BG_DARK, sz=16)
    # Product photo
    paste_img_fit(canvas, photo, int(x + 18), int(y + 60), int(w - 36), int(h - 175), border=BORDER_SOFT)
    # Product title
    draw_text_left(d, x + 18, y + h - 104, int(w - 36), title, F(16, bold=True), WHITE, gap=4)
    if status_pill:
        st_txt, st_col = status_pill
        draw_badge(d, x + 18, y + h - 42, w - 36, 30, st_txt, fill=st_col, fg=WHITE, sz=14)


def draw_spotlight_overlay(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int] = YELLOW,
    pulse: float = 0.0,
) -> None:
    """Highlight a region of an existing chart/screenshot with glowing border & callout pill."""
    x1, y1, x2, y2 = box
    d = ImageDraw.Draw(canvas)
    pad = int(3 * math.sin(pulse * 2 * math.pi))
    d.rounded_rectangle((x1 - pad, y1 - pad, x2 + pad, y2 + pad), radius=12, outline=color, width=5)
    # Callout pill above or below box
    f = F(17, bold=True)
    tw = int(draw.textlength(label, font=f)) if (draw := d) else 200
    pw = min(W - 40, tw + 28)
    px = max(20, min(W - pw - 20, (x1 + x2 - pw) // 2))
    py = y1 - 44 if y1 > 110 else y2 + 10
    draw_badge(d, px, py, pw, 36, label, fill=color, fg=BG_DARK, sz=17)


def apply_subtitle_and_bar(img: Image.Image, caption: str, global_progress: float) -> Image.Image:
    d = ImageDraw.Draw(img)
    # Compact modern YouTube caption overlay at y=624..710
    d.rectangle((0, 622, W, 712), fill=(9, 14, 24))
    d.line((0, 622, W, 622), fill=BORDER_SOFT, width=1)
    f = F(22, bold=False)
    lines = wrap(d, caption, f, W - 120)
    if len(lines) > 2:
        f = F(19, bold=False)
        lines = wrap(d, caption, f, W - 90)
    bb = f.getbbox("Ag")
    lh = (bb[3] - bb[1]) + 7
    th = len(lines) * lh - 7
    cy = 624 + (86 - th) / 2
    for ln in lines[:3]:
        tw = d.textlength(ln, font=f)
        d.text(((W - tw) / 2, cy), ln, font=f, fill=WHITE)
        cy += lh

    # Ultra-slim progress bar y=712..720
    d.rectangle((0, 712, W, 720), fill=(26, 38, 60))
    d.rectangle((0, 712, int(W * clamp01(global_progress)), 720), fill=GREEN)
    return img


# ==============================================================================
# AUDIO: VIETNAMESE TTS + SOFT AMBIENT LO-FI BED
# ==============================================================================

def clean_spoken_vi(text: str) -> str:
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
        ("Ablation", "cắt bỏ Ablation"),
        ("FAISS", "Phai ét"),
        ("LoRA", "Lo Ra"),
        ("OCR", "O C R"),
        ("Naive Fusion", "ghép nối tĩnh Naive Fusion"),
    ]
    out = text
    for a, b in repl:
        out = out.replace(a, b)
    return out


def synth_lofi_bed(duration_s: float, wav_path: Path, sr: int = 44100) -> None:
    """Synthesize a gentle, warm, non-distracting ambient chord pad (Cmaj7-Am7-Fmaj7-G6)."""
    n = int((duration_s + 1.0) * sr)
    t = np.linspace(0, n / sr, n, endpoint=False, dtype=np.float32)
    chords = [
        [261.63, 329.63, 392.00, 493.88],  # Cmaj7
        [220.00, 261.63, 329.63, 392.00],  # Am7
        [174.61, 220.00, 261.63, 329.63],  # Fmaj7
        [196.00, 246.94, 293.66, 329.63],  # G6
    ]
    bar_s = 4.0
    sig = np.zeros(n, dtype=np.float32)
    num_bars = int(math.ceil((n / sr) / bar_s))
    for b in range(num_bars):
        i0 = int(b * bar_s * sr)
        i1 = min(n, int((b + 1) * bar_s * sr))
        if i1 <= i0:
            break
        lt = t[i0:i1] - b * bar_s
        # Soft attack/release envelope per bar
        env = np.minimum(lt / 0.45, 1.0) * np.minimum((bar_s - lt) / 0.55, 1.0)
        env = np.clip(env, 0.0, 1.0)
        freqs = chords[b % len(chords)]
        chord_wave = np.zeros(i1 - i0, dtype=np.float32)
        for f in freqs:
            chord_wave += 0.22 * np.sin(2.0 * math.pi * f * lt) + 0.05 * np.sin(2.0 * math.pi * (f * 2.0) * lt)
        # Gentle bass root one octave lower
        chord_wave += 0.16 * np.sin(2.0 * math.pi * (freqs[0] * 0.5) * lt)
        sig[i0:i1] = chord_wave * env

    # Very soft level (~ -27 dB) so voiceover stays 100% crystal clear
    sig = np.clip(sig * 0.055, -0.9, 0.9)
    # Fade in/out at episode edges
    fade_n = min(int(1.2 * sr), n // 4)
    sig[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    sig[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    pcm = (sig * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


@dataclass
class Beat:
    """One animated visual beat synchronized to 1–2 crisp spoken sentences."""
    caption: str
    render_fn: Callable[[float], Image.Image]  # t in [0.0, 1.0] -> RGB 1280x720 (before subtitle)
    pause_after: float = 0.42


def compile_episode(
    ep_id: str,
    ep_tag: str,
    topic_title: str,
    beats: List[Beat],
    out_mp4: Path,
    cache_dir: Path,
    preview_dir: Path | None = None,
) -> float:
    """Synthesize voiceover, stream 24fps animated frames directly into ffmpeg, and mix ambient bed."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate/load TTS MP3 for each beat
    beat_audio: List[Tuple[Path, float]] = []
    for idx, b in enumerate(beats):
        mp3 = cache_dir / f"{ep_id}_b{idx:02d}.mp3"
        if not (mp3.exists() and mp3.stat().st_size > 1500):
            spoken = clean_spoken_vi(b.caption)
            for attempt in range(4):
                try:
                    gTTS(text=spoken, lang="vi", slow=False).save(str(mp3))
                    if mp3.exists() and mp3.stat().st_size > 1500:
                        break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
            time.sleep(0.10)
        raw_dur = float(MP3(str(mp3)).info.length)
        dur = raw_dur / ATEMPO + b.pause_after
        beat_audio.append((mp3, dur))

    total_dur = sum(d for _, d in beat_audio)
    total_frames = sum(max(1, int(round(d * FPS))) for _, d in beat_audio)

    with tempfile.TemporaryDirectory(prefix=f"yt_{ep_id}_") as tmp_str:
        tmp = Path(tmp_str)

        # 2. Build unified voice track WAV (tempo-adjusted + padded per beat to exact frame count!)
        voice_wavs: List[Path] = []
        concat_aud = tmp / "voice_concat.txt"
        for idx, ((mp3, dur), b) in enumerate(zip(beat_audio, beats)):
            n_frames = max(1, int(round(dur * FPS)))
            exact_dur = n_frames / FPS
            vwav = tmp / f"v_{idx:02d}.wav"
            cmd_a = [
                ffmpeg, "-y", "-i", str(mp3),
                "-af", f"atempo={ATEMPO:.2f},apad=whole_dur={exact_dur:.4f}",
                "-t", f"{exact_dur:.4f}",
                "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                str(vwav),
            ]
            r = subprocess.run(cmd_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"Audio prep failed for {ep_id} beat {idx}: {r.stderr[-400:]}")
            voice_wavs.append(vwav)

        with open(concat_aud, "w", encoding="utf-8") as f:
            for p in voice_wavs:
                f.write(f"file '{str(p).replace(chr(92), '/')}'\n")

        full_voice = tmp / "voice_full.wav"
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_aud), "-c", "copy", str(full_voice)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        # 3. Synthesize subtle warm lo-fi music bed & mix with voice
        bed_wav = tmp / "lofi_bed.wav"
        synth_lofi_bed(total_dur, bed_wav)
        mixed_audio = tmp / "mixed.m4a"
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(full_voice),
                "-i", str(bed_wav),
                "-filter_complex", "[0:a]volume=1.08[v];[1:a]volume=0.85[m];[v][m]amix=inputs=2:duration=first:dropout_transition=2[a]",
                "-map", "[a]",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                str(mixed_audio),
            ],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        # 4. Stream 24fps animated frames directly into ffmpeg H.264 encoder!
        cmd_v = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
            "-i", "pipe:0",
            "-i", str(mixed_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            "-shortest",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd_v, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        if preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)

        try:
            g_frame = 0
            for b_idx, (b, (_, dur)) in enumerate(zip(beats, beat_audio)):
                n_frames = max(1, int(round(dur * FPS)))
                for f_i in range(n_frames):
                    t_local = f_i / max(1, n_frames - 1)
                    g_prog = (g_frame + 1) / max(1, total_frames)
                    frame = b.render_fn(t_local)
                    frame = apply_subtitle_and_bar(frame, b.caption, g_prog)
                    proc.stdin.write(frame.tobytes())
                    if preview_dir is not None and f_i == int(n_frames * 0.78) and (b_idx in (0, 2, 4, len(beats) - 1)):
                        frame.save(str(preview_dir / f"{ep_id}_b{b_idx:02d}.png"))
                    g_frame += 1
        except Exception:
            proc.kill()
            proc.wait()
            raise

        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg video encode failed for {ep_id}:\n{err.decode('utf-8', errors='ignore')[-800:]}")

    return total_dur
