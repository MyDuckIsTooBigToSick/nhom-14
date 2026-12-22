"""Part 2A: Lightweight Packaging OCR Extractor for Multimodal E-Commerce Product Matching.

Uses `rapidocr_onnxruntime` (CPU ONNX PaddleOCR, zero GPU VRAM overhead) with MD5-keyed caching
to extract visible brand names, model codes, capacities, and product labels directly from
product photos — rescuing missing/spam titles and exposing fine-grained sibling-SKU differences
that frozen CLIP ViT-B/32 (224x224, patch 32) cannot see.
"""

from __future__ import annotations

import hashlib
import io
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.noise_engine import strip_vn_diacritics

# Marketplace promo/banner phrases frequently overlaid on product thumbnails that should be filtered out
OCR_PROMO_STOP_PATTERNS = [
    r"\bflash\s*sale\b",
    r"\bfree\s*ship(\s*xtra|\s*max)?\b",
    r"\bvoucher(\s*xtra|\s*shop|\s*den)?\b",
    r"\bhot\s*deal\w*\b",
    r"\bsieu+\s*(?:sale|uu\s*dai|dai)\w*\b",
    r"\bshopee\b",
    r"\blazada\b",
    r"\bl?m?lazmall\b",
    r"\btiki\b",
    r"\bmall(\s*100)?\b",
    r"\b100\s*%?\s*auth\b",
    r"\bauth\b",
    r"\bre\s*vo\s*dich\b",
    r"\bhoan\s*xu\b",
    r"\bmien\s*phi\b",
    r"\bvan\s*chuyen\b",
    r"\bgiao\s*hang\b",
    r"\btra\s*gop\b",
    r"\bmua\s*\d+\s*tang\s*\d+\b",
    r"\bgiam\s*\d+\s*%\b",
    r"-?\b\d{1,2}\s*%\b",
    r"\b\d{2,3}k\b",
]
_PROMO_RE = re.compile("|".join(OCR_PROMO_STOP_PATTERNS), flags=re.IGNORECASE)


def _clean_ocr_segment(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    ascii_s = strip_vn_diacritics(s).lower()
    # Drop pure promo overlay banners
    if _PROMO_RE.search(ascii_s):
        cleaned = _PROMO_RE.sub(" ", ascii_s)
        cleaned = re.sub(r"[^a-z0-9.\-/+]+", " ", cleaned).strip()
        if len(cleaned) < 3:
            return ""
        return cleaned
    # Keep informative alphanumeric / Vietnamese text segments
    s_clean = re.sub(r"\s+", " ", s).strip()
    if len(re.sub(r"[^a-zA-Z0-9\u00C0-\u1EF9]", "", s_clean)) < 2:
        return ""
    return s_clean


_OCR_FILLER_WORDS = {
    "chinh", "hang", "freeship", "xtra", "max", "gia", "re", "soc", "sap", "san",
    "flash", "sale", "hot", "deal", "voucher", "mall", "uy", "tin", "auth", "fullbox",
    "nguyen", "seal", "bao", "hanh", "thang", "nam", "tang", "kem", "qua", "giao",
    "nhanh", "hoa", "toc", "toan", "quoc", "hoan", "xu", "ban", "chay", "moi", "nhat",
    "loai", "cam", "ket", "tra", "gop", "date", "kho", "xa", "sieu", "vo", "dich",
    "tot", "cao", "cap", "chat", "luong", "cho", "moi", "da", "nguoi", "dung", "tai",
    "nha", "tien", "loi", "nhap", "khau", "noi", "dia", "san", "pham", "hang", "dep",
    "xinh", "chuan", "xin", "gia", "sieu", "hoi", "mua", "ngay", "hom", "nay",
}


def should_run_ocr(title: str, img_missing: bool = False) -> bool:
    """Information-density OCR trigger: runs OCR on missing/short titles OR long spam-heavy vague titles."""
    if img_missing:
        return False
    raw = (title or "").strip()
    if len(raw) < 24:
        return True
    ascii_s = strip_vn_diacritics(raw).lower()
    no_brackets = re.sub(r"\[[^\]]*\]", " ", ascii_s)
    no_promo = _PROMO_RE.sub(" ", no_brackets)
    toks = re.findall(r"[a-z0-9]+", no_promo)
    if not toks:
        return True
    # Any concrete model code or numeric spec (e.g. 473ml, 16gb, rtx4060, shd6011) means title is already informative
    has_spec_or_code = bool(
        re.search(r"\b(?:[a-z]{1,5}\d{2,5}[a-z0-9]*|\d+(?:[.,]\d+)?\s*(?:ml|l|lit|g|gr|kg|gb|tb|mm|cm|w|kw|inch))\b", no_promo)
    )
    info_toks = [t for t in toks if len(t) >= 2 and t not in _OCR_FILLER_WORDS]
    if len(info_toks) <= 2:
        return True
    all_raw_toks = re.findall(r"[a-z0-9]+", ascii_s)
    info_ratio = len(info_toks) / max(len(all_raw_toks), 1)
    if (not has_spec_or_code) and len(info_toks) <= 4 and info_ratio <= 0.45:
        return True
    return False


def _image_digest(img: Image.Image) -> str:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail((160, 160), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=75)
    return hashlib.md5(buf.getvalue()).hexdigest()


class PackagingOCR:
    """Lazy-loaded RapidOCR wrapper with promo-banner filtering and LRU image cache."""

    def __init__(self, cache_size: int = 1024, min_confidence: float = 0.50):
        self.cache_size = cache_size
        self.min_confidence = min_confidence
        self._engine = None
        self._available: Optional[bool] = None
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _ensure_loaded(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
            self._available = True
        except Exception:
            self._engine = None
            self._available = False
        return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    def extract_text(self, img: Optional[Image.Image], filter_promo: bool = True) -> Dict[str, Any]:
        """Run OCR on a PIL image and return raw + promo-filtered packaging text."""
        empty = {"raw_text": "", "clean_text": "", "segments": [], "confidence": 0.0, "elapsed_ms": 0.0, "cached": False}
        if img is None:
            return empty

        rgb = img.convert("RGB")
        # Skip flat / missing placeholder images immediately
        arr_small = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        if float(arr_small.std()) < 4.5:
            return empty

        key = f"{_image_digest(rgb)}:{int(filter_promo)}"
        if key in self._cache:
            self._cache.move_to_end(key)
            hit = dict(self._cache[key])
            hit["cached"] = True
            return hit

        if not self._ensure_loaded():
            return empty

        t0 = time.perf_counter()
        # Resize very large images for fast CPU inference while keeping label text crisp
        proc = rgb.copy()
        max_side = max(proc.size)
        if max_side > 640:
            proc.thumbnail((640, 640), Image.Resampling.LANCZOS)
        elif max_side < 200:
            scale = 256.0 / max(1, max_side)
            proc = proc.resize((int(proc.width * scale), int(proc.height * scale)), Image.Resampling.BICUBIC)

        np_img = np.asarray(proc)
        try:
            res, _ = self._engine(np_img)
        except Exception:
            return empty

        raw_parts: List[str] = []
        clean_parts: List[str] = []
        confs: List[float] = []

        if res:
            for item in res:
                if len(item) < 3:
                    continue
                txt = str(item[1] or "").strip()
                try:
                    conf = float(item[2])
                except Exception:
                    conf = 0.0
                if not txt or conf < self.min_confidence:
                    continue
                raw_parts.append(txt)
                confs.append(conf)
                if filter_promo:
                    c_seg = _clean_ocr_segment(txt)
                    if c_seg:
                        clean_parts.append(c_seg)
                else:
                    clean_parts.append(txt)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out = {
            "raw_text": " ".join(raw_parts).strip(),
            "clean_text": " ".join(clean_parts).strip(),
            "segments": clean_parts,
            "confidence": round(float(np.mean(confs)), 3) if confs else 0.0,
            "elapsed_ms": elapsed_ms,
            "cached": False,
        }
        self._cache[key] = out
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return dict(out)

    def augment_title(self, title: str, img: Optional[Image.Image], max_extra_tokens: int = 12) -> Tuple[str, str]:
        """Augment a product title with novel packaging tokens read via OCR (returns enriched_title, ocr_clean_text)."""
        ocr_info = self.extract_text(img, filter_promo=True)
        ocr_txt = ocr_info["clean_text"]
        base_title = (title or "").strip()
        if not ocr_txt:
            return base_title, ""
        if not base_title:
            return ocr_txt, ocr_txt

        base_norm = strip_vn_diacritics(base_title).lower()
        base_tokens = set(re.findall(r"[a-z0-9]+", base_norm))
        novel: List[str] = []
        for tok in re.findall(r"[a-zA-Z0-9\u00C0-\u1EF9.\-/+]+", ocr_txt):
            t_norm = re.sub(r"[^a-z0-9]+", "", strip_vn_diacritics(tok).lower())
            if len(t_norm) < 2:
                continue
            if t_norm not in base_tokens and t_norm not in base_norm:
                novel.append(tok)
                base_tokens.add(t_norm)
            if len(novel) >= max_extra_tokens:
                break

        if not novel:
            return base_title, ocr_txt
        return f"{base_title} [OCR: {' '.join(novel)}]", ocr_txt
