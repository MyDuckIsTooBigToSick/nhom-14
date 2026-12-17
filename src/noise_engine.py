"""Realistic E-Commerce Multimodal Noise Injection & Intrinsic Quality Cues.

Simulates the 4 major noise modalities observed in real-world e-commerce catalogs:
1. Image Noise: Gaussian blur, promotional banners/watermarks, random occlusion, missing image.
2. Text Noise: Word deletion, character typos/swaps, SEO keyword stuffing, missing text.
3. Cross-Modal Noise: Mismatched/corrupted modality pairs.
4. Label Noise: Symmetric and class-conditional (asymmetric) label flips during training.

Also computes lightweight intrinsic quality cues per image and per text that require
NO ground-truth labels and can be used directly at inference time by the Adaptive Gate.
"""

from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SPAM_KEYWORDS = [
    # English e-commerce SEO spam
    "freeship",
    "flash sale",
    "hot deal",
    "best seller",
    "authentic 100%",
    "super cheap",
    "fast delivery",
    "promo 50%",
    "limited offer",
    "top quality",
    "discount",
    "clearance",
    "new arrival",
    "voucher",
    # Vietnamese Shopee/Lazada SEO spam
    "giá rẻ",
    "gia re",
    "chính hãng",
    "chinh hang",
    "xả kho",
    "xa kho",
    "hỏa tốc",
    "hoa toc",
    "siêu sale",
    "sieu sale",
    "freeship xtra",
    "hàng loại 1",
    "hang loai 1",
    "bán chạy",
    "ban chay",
    "giảm giá",
    "giam gia",
    "hoàn xu",
    "hoan xu",
    "quà tặng",
]

VN_SPAM_KEYWORDS = [
    "freeship xtra",
    "giá rẻ sập sàn",
    "chính hãng 100%",
    "xả kho siêu sale",
    "giao hỏa tốc",
    "hoàn xu voucher",
    "hàng loại 1 bán chạy",
    "giảm giá 50%",
    "flash sale hôm nay",
    "mall uy tín",
]

BANNER_TEXTS = [
    "FLASH SALE -50%",
    "FREESHIP XTRA",
    "SHOPEE / LAZMALL",
    "HOT DEAL 99K",
    "MALL 100% AUTH",
    "SIÊU SALE HÔM NAY",
]


def _ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


# ---------------------------------------------------------------------------
# Image Noise Generators
# ---------------------------------------------------------------------------
def add_promo_banner(img: Image.Image, rng: random.Random, severity: float = 1.0) -> Image.Image:
    """Overlay e-commerce promotional frame, stickers, and watermark bars."""
    out = _ensure_rgb(img).copy()
    w, h = out.size
    draw = ImageDraw.Draw(out, "RGBA")

    # Top and/or bottom bright promo bar
    bar_h = max(18, int(h * (0.14 + 0.18 * severity)))
    color_choices = [
        (235, 35, 35, 225),
        (255, 115, 0, 225),
        (240, 195, 0, 225),
        (25, 115, 232, 220),
    ]
    c1 = rng.choice(color_choices)
    draw.rectangle([0, 0, w, bar_h], fill=c1)
    draw.rectangle([0, h - bar_h, w, h], fill=rng.choice(color_choices))

    # Colored border frame
    border = max(4, int(min(w, h) * 0.04 * (0.6 + severity)))
    draw.rectangle([0, 0, w - 1, h - 1], outline=(255, 40, 40, 255), width=border)

    # Corner badge / sticker
    badge_w = int(w * (0.35 + 0.25 * severity))
    badge_h = int(h * (0.18 + 0.14 * severity))
    draw.rectangle([w - badge_w, bar_h, w, bar_h + badge_h], fill=(255, 230, 0, 235))

    # Text overlay
    txt = rng.choice(BANNER_TEXTS)
    draw.text((6, 4), txt, fill=(255, 255, 255, 255))
    draw.text((6, h - bar_h + 4), rng.choice(BANNER_TEXTS), fill=(255, 255, 255, 255))

    # Diagonal watermark stripes at high severity
    if severity >= 0.5:
        for offset in range(-h, w, max(28, int(56 - 20 * severity))):
            draw.line([(offset, 0), (offset + h, h)], fill=(255, 255, 255, 115), width=6)

    return out


def add_random_occlusion(img: Image.Image, rng: random.Random, severity: float = 1.0) -> Image.Image:
    """Occlude a central/random patch simulating clutter, stickers, or cropped product."""
    out = _ensure_rgb(img).copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    n_patches = 1 if severity < 0.6 else 2
    for _ in range(n_patches):
        pw = int(w * rng.uniform(0.35, 0.55 + 0.2 * severity))
        ph = int(h * rng.uniform(0.35, 0.55 + 0.2 * severity))
        x0 = rng.randint(0, max(0, w - pw))
        y0 = rng.randint(0, max(0, h - ph))
        fill_color = rng.choice([(245, 245, 245), (30, 30, 30), (220, 40, 40), (240, 200, 30)])
        draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=fill_color)
    return out


def add_blur_and_pixel_noise(img: Image.Image, rng: random.Random, severity: float = 1.0) -> Image.Image:
    """Apply heavy motion/Gaussian blur + sensor noise."""
    out = _ensure_rgb(img).copy()
    radius = 2.5 + 4.5 * severity
    out = out.filter(ImageFilter.GaussianBlur(radius=radius))
    arr = np.asarray(out, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    sigma = 15.0 + 35.0 * severity
    arr = np.clip(arr + np_rng.normal(0.0, sigma, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_missing_image(size: Tuple[int, int] = (224, 224)) -> Image.Image:
    """Simulate broken/unavailable image URL (gray placeholder)."""
    return Image.new("RGB", size, color=(128, 128, 128))


def corrupt_image(
    img: Image.Image,
    rng: random.Random,
    mode: str = "mixed",
    severity: float = 0.8,
) -> Tuple[Image.Image, str]:
    """Corrupt an e-commerce product image according to mode and severity."""
    img = _ensure_rgb(img)
    if mode == "mixed":
        chosen = rng.choices(
            ["blur", "banner", "occlusion", "missing"],
            weights=[0.30, 0.30, 0.25, 0.15],
            k=1,
        )[0]
    else:
        chosen = mode

    if chosen == "blur":
        return add_blur_and_pixel_noise(img, rng, severity=severity), "blur"
    if chosen == "banner":
        return add_promo_banner(img, rng, severity=severity), "banner"
    if chosen == "occlusion":
        return add_random_occlusion(img, rng, severity=severity), "occlusion"
    if chosen == "missing":
        return make_missing_image(img.size), "missing"
    return img, "clean"


# ---------------------------------------------------------------------------
# Text Noise Generators
# ---------------------------------------------------------------------------
def _inject_typo(word: str, rng: random.Random) -> str:
    if len(word) <= 3:
        return word
    op = rng.choice(["swap", "drop", "replace"])
    idx = rng.randint(1, len(word) - 2)
    if op == "swap":
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2 :]
    if op == "drop":
        return word[:idx] + word[idx + 1 :]
    rep = rng.choice("abcdefghijklmnopqrstuvwxyz")
    return word[:idx] + rep + word[idx + 1 :]


def corrupt_text(
    text: str,
    rng: random.Random,
    mode: str = "mixed",
    severity: float = 0.8,
) -> Tuple[str, str]:
    """Corrupt an e-commerce product title simulating marketplace text noise."""
    text = (text or "").strip()
    if mode == "mixed":
        chosen = rng.choices(
            ["drop", "typo", "spam", "missing"],
            weights=[0.30, 0.25, 0.30, 0.15],
            k=1,
        )[0]
    else:
        chosen = mode

    words = text.split()
    if chosen == "missing" or len(words) == 0:
        return "", "missing"

    if chosen == "drop":
        keep_prob = max(0.15, 0.65 - 0.45 * severity)
        kept = [w for w in words if rng.random() < keep_prob]
        if not kept:
            kept = [rng.choice(words)]
        return " ".join(kept), "drop"

    if chosen == "typo":
        typo_prob = min(0.9, 0.35 + 0.50 * severity)
        corrupted = [_inject_typo(w, rng) if rng.random() < typo_prob else w for w in words]
        return " ".join(corrupted), "typo"

    if chosen == "spam":
        # Keep only a fragment of the original title and flood with SEO spam keywords
        keep_k = max(1, int(len(words) * max(0.2, 0.7 - 0.4 * severity)))
        core = words[:keep_k]
        n_spam = max(3, int(3 + 5 * severity))
        spam = rng.choices(SPAM_KEYWORDS, k=n_spam)
        merged = spam[: n_spam // 2] + core + spam[n_spam // 2 :]
        return " ".join(merged), "spam"

    return text, "clean"


# ---------------------------------------------------------------------------
# Intrinsic Quality Cues (Label-free diagnostics used by NAM-PM Adaptive Gate)
# ---------------------------------------------------------------------------
def compute_image_quality_cues(img: Image.Image) -> np.ndarray:
    """Compute 6 lightweight intrinsic visual quality indicators in [0, ~1] scale.

    Features:
      0: is_missing_or_flat  (1.0 if image variance is near zero)
      1: log_laplacian_var   (sharpness indicator; low -> blurry or flat)
      2: std_intensity       (global contrast)
      3: border_saturation   (high saturated border pixels -> promo frame/banner cue)
      4: extreme_pixel_ratio (fraction of near-pure-black/white/saturated overlay pixels)
      5: color_entropy_proxy (normalized histogram entropy of grayscale image)
    """
    arr = np.asarray(_ensure_rgb(img), dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    std_val = float(gray.std())
    is_flat = 1.0 if std_val < 0.015 else 0.0

    # Discrete 2D Laplacian for sharpness estimation
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(lap.var())
    log_lap = float(np.clip(math.log1p(lap_var * 1000.0) / 6.0, 0.0, 1.5))

    # Border saturation (top/bottom 18% strips often carry promo banners)
    h = arr.shape[0]
    strip = max(4, int(h * 0.18))
    border_pixels = np.concatenate([arr[:strip, :, :], arr[-strip:, :, :]], axis=0)
    cmax = border_pixels.max(axis=2)
    cmin = border_pixels.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / (cmax + 1e-5), 0.0)
    border_sat = float((sat > 0.72).mean())

    # Extreme / solid overlay pixel ratio
    cmax_all = arr.max(axis=2)
    cmin_all = arr.min(axis=2)
    sat_all = np.where(cmax_all > 1e-5, (cmax_all - cmin_all) / (cmax_all + 1e-5), 0.0)
    extreme_ratio = float(((sat_all > 0.80) | (gray < 0.04)).mean())

    # Histogram entropy
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0))
    probs = hist / (hist.sum() + 1e-8)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)) / 5.0)  # normalized by log2(32)=5

    return np.array(
        [is_flat, log_lap, std_val * 3.0, border_sat, extreme_ratio, entropy],
        dtype=np.float32,
    )


def compute_text_quality_cues(text: str) -> np.ndarray:
    """Compute 6 lightweight intrinsic textual quality indicators.

    Features:
      0: is_missing          (1.0 if empty/blank)
      1: norm_word_count     (log1p(words) / 4.0)
      2: norm_char_len       (log1p(chars) / 5.5)
      3: spam_keyword_ratio  (fraction of matched promotional/SEO spam terms)
      4: digit_spec_ratio    (fraction of tokens containing model numbers/specs)
      5: unique_token_ratio  (lexical diversity; drops under keyword repetition)
    """
    raw = (text or "").strip()
    if not raw:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    lower = raw.lower()
    words = re.findall(r"\w+", lower)
    n_words = len(words)
    if n_words == 0:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    norm_words = float(min(1.5, math.log1p(n_words) / 4.0))
    norm_chars = float(min(1.5, math.log1p(len(raw)) / 5.5))

    spam_hits = sum(1 for kw in SPAM_KEYWORDS if kw in lower)
    spam_ratio = float(min(1.0, spam_hits / max(1.0, n_words / 2.5)))

    digit_tokens = sum(1 for w in words if any(ch.isdigit() for ch in w))
    digit_ratio = float(digit_tokens / n_words)

    unique_ratio = float(len(set(words)) / n_words)

    return np.array(
        [0.0, norm_words, norm_chars, spam_ratio, digit_ratio, unique_ratio],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Label Noise Injection (Training set only)
# ---------------------------------------------------------------------------
def inject_label_noise(
    labels: np.ndarray,
    noise_rate: float,
    seed: int = 42,
    asymmetric: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flip a fraction of binary training labels.

    Returns:
      noisy_labels: flipped label array (float32)
      is_flipped: boolean mask indicating corrupted labels
    """
    noisy = labels.copy().astype(np.float32)
    n = len(noisy)
    if noise_rate <= 0.0:
        return noisy, np.zeros(n, dtype=bool)

    rng = np.random.default_rng(seed)
    if not asymmetric:
        flip_mask = rng.random(n) < noise_rate
    else:
        # Realistic marketplace label noise: false negatives (missed duplicates)
        # happen more often than false positives
        p_flip = np.where(noisy > 0.5, min(0.9, noise_rate * 1.3), noise_rate * 0.7)
        flip_mask = rng.random(n) < p_flip

    noisy[flip_mask] = 1.0 - noisy[flip_mask]
    return noisy, flip_mask
