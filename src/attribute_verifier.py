"""Stage 3 Fine-Grained SKU Attribute & Packaging Variant Verifier for Vietnamese E-Commerce.

Addresses the classic "Hard Negative / Sibling-SKU" failure mode of bi-encoders
(e.g. CeraVe Moisturizing Lotion 473ml vs CeraVe Foaming Facial Cleanser 473ml,
iPhone 15 128GB vs 256GB, Sunhouse SHD6011 vs SHD6860, Shampoo vs Conditioner)
where two products share the same brand, bottle/packaging silhouette, and promo layout
so CLIP visual similarity stays high (~0.74) despite different functions, ingredients,
formulas, capacities, model codes, or variant colors.

Designed to stay 100% noise-safe:
  - Never triggers false conflicts when either side has missing/corrupted text.
  - Only flags explicit, mutually exclusive attribute contradictions present on BOTH sides.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", (text or "").lower())
    s = re.sub(r"[\[\]\(\)\{\},/|•·\-–—_+*]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Mutually exclusive PRIMARY product-type / function groups (Vietnamese + English)
# Notice: use head-noun phrases ("sữa dưỡng ẩm", "kem dưỡng", "lotion") rather than bare
# benefit words ("dưỡng ẩm") so "sữa rửa mặt giúp dưỡng ẩm dịu nhẹ" is classified strictly
# as Cleanser, NOT Moisturizer!
PRODUCT_TYPES: List[Tuple[str, str, List[str]]] = [
    # Cosmetics & Skincare (distinct functions even under same brand like CeraVe, La Roche-Posay, Cetaphil)
    ("cleanser", "Sữa rửa mặt / Gel rửa mặt (Cleanser)", [
        r"\bsữa rửa mặt\b", r"\bgel rửa mặt\b", r"\bbọt rửa mặt\b", r"\bnước rửa mặt\b",
        r"\bfacial cleanser\b", r"\bfoaming cleanser\b", r"\bhydrating cleanser\b",
        r"\bcleansing gel\b", r"\bcleansing foam\b", r"\bface wash\b", r"\bcleanser\b",
    ]),
    ("moisturizer", "Sữa dưỡng ẩm / Kem dưỡng (Lotion / Cream)", [
        r"\bsữa dưỡng ẩm\b", r"\bsữa dưỡng thể\b", r"\bkem dưỡng ẩm\b", r"\bkem dưỡng da\b",
        r"\bdưỡng ẩm toàn thân\b", r"\bmoisturiz\w*\s+lotion\b", r"\bmoisturiz\w*\s+cream\b",
        r"\bdaily moisturiz\w*\b", r"\bbody lotion\b", r"\blotion\b", r"\bmoisturizer\b",
    ]),
    ("sunscreen", "Kem chống nắng (Sunscreen)", [
        r"\bkem chống nắng\b", r"\bsữa chống nắng\b", r"\bgel chống nắng\b", r"\bxịt chống nắng\b",
        r"\bsunscreen\b", r"\bsunblock\b", r"\bsun cream\b",
    ]),
    ("serum", "Tinh chất / Serum", [
        r"\bserum\b", r"\btinh chất\b", r"\bampoule\b", r"\bessence\b",
    ]),
    ("toner", "Nước hoa hồng / Toner", [
        r"\btoner\b", r"\bnước hoa hồng\b", r"\bnước cân bằng\b",
    ]),
    ("makeup_remover", "Nước / Dầu tẩy trang", [
        r"\btẩy trang\b", r"\bmicellar\b", r"\bmakeup remover\b",
    ]),
    ("exfoliant", "Tẩy tế bào chết (Scrub / Exfoliant)", [
        r"\btẩy tế bào chết\b", r"\btẩy da chết\b", r"\bexfoliat\w*\b", r"\bscrub\b",
    ]),
    ("shampoo", "Dầu gội (Shampoo)", [
        r"\bdầu gội\b", r"\bgội đầu\b", r"\bdầu khô\b", r"\bdry shampoo\b", r"\bshampoo\b",
    ]),
    ("conditioner", "Dầu xả / Kem ủ tóc (Conditioner)", [
        r"\bdầu xả\b", r"\bdầu gội xả\b", r"\bkem xả\b", r"\bủ tóc\b", r"\bconditioner\b",
    ]),
    ("body_wash", "Sữa tắm (Body Wash)", [
        r"\bsữa tắm\b", r"\bgel tắm\b", r"\bbody wash\b", r"\bshower gel\b",
    ]),
    ("lip_scrub", "Tẩy tế bào chết môi (Lip Scrub)", [
        r"\btẩy tế bào chết môi\b", r"\btẩy da chết môi\b", r"\blip\s*scrub\b",
        r"\bpantenolips\s*scrub\b", r"\bscrub\b",
    ]),
    ("sleeping_mask", "Mặt nạ ngủ (Sleeping Mask)", [
        r"\bmặt nạ ngủ\b", r"\bsleeping mask\b", r"\blip sleeping\b",
    ]),
    ("sheet_mask", "Mặt nạ giấy / Mặt nạ thạch (Mask)", [
        r"\bmặt nạ giấy\b", r"\bmặt nạ thạch\b", r"\bmặt nạ dưỡng\b", r"\bmặt nạ\b",
        r"\bsheet mask\b", r"\bhyper mask\b", r"\bmask\b",
    ]),
    ("toner_pad", "Toner Pad / Miếng cân bằng da", [
        r"\btoner pad\b", r"\bpad chuyên biệt\b",
    ]),
    ("lip_balm", "Son dưỡng môi (Lip Balm / Healbalm / Healssence)", [
        r"\bson dưỡng môi\b", r"\bson dưỡng\b", r"\bdưỡng môi\b", r"\blip balm\b",
        r"\bhealbalm\b", r"\bhealssence\b",
    ]),
    ("lipstick", "Son màu / Son thỏi / Son kem (Lipstick)", [
        r"\bson thỏi\b", r"\bson kem\b", r"\bson lì\b", r"\bson bóng\b",
        r"\blipstick\b", r"\blip tint\b",
    ]),
    ("perfume", "Nước hoa / Tinh dầu thơm", [
        r"\bnước hoa\b", r"\btinh dầu thơm\b", r"\bperfume\b", r"\beau de\b",
    ]),
    # Home & Kitchen
    ("pan", "Chảo (Pan)", [r"\bchảo\b", r"\bfrying pan\b", r"\bskillet\b"]),
    ("pot", "Nồi (Pot)", [r"\bnồi inox\b", r"\bnồi nấu\b", r"\bnồi lẩu\b", r"\bnồi mì\b", r"\bnồi cơm\b", r"\bnồi chiên\b"]),
    ("stove", "Bếp điện / Bếp từ / Bếp hồng ngoại", [r"\bbếp hồng ngoại\b", r"\bbếp từ\b", r"\bbếp điện\b", r"\bbếp gas\b"]),
    ("blender", "Máy xay / Máy ép", [r"\bmáy xay\b", r"\bmáy ép\b", r"\bblender\b"]),
    ("vacuum", "Máy hút bụi", [r"\bmáy hút bụi\b", r"\bvacuum\b"]),
    # Electronics & Accessories
    ("phone_case", "Ốp lưng điện thoại", [r"\bốp lưng\b", r"\bốp điện thoại\b", r"\bphone case\b"]),
    ("screen_protector", "Kính cường lực", [r"\bcường lực\b", r"\bscreen protector\b"]),
    ("charger_cable", "Cáp sạc / Dây sạc", [r"\bcáp sạc\b", r"\bdây sạc\b", r"\bcharging cable\b"]),
    ("charger_adapter", "Củ sạc / Bộ sạc", [r"\bcủ sạc\b", r"\bcốc sạc\b", r"\bcharger adapter\b"]),
    ("earphones", "Tai nghe", [r"\btai nghe\b", r"\bearbuds\b", r"\bheadphone\b", r"\bairpods\b"]),
    ("camera", "Camera an ninh / Giám sát", [r"\bcamera\b"]),
    ("tablet", "Máy tính bảng", [r"\bmáy tính bảng\b", r"\btablet\b", r"\bipad\b"]),
    # Fashion
    ("hat", "Mũ / Nón", [r"\bmũ\b", r"\bnón\b", r"\bberet\b", r"\bcap\b"]),
    ("jacket", "Áo khoác", [r"\báo khoác\b", r"\bcadigan\b", r"\bcardigan\b", r"\bjacket\b", r"\bhoodie\b"]),
    ("sandals", "Dép / Xăng đan", [r"\bxăng đan\b", r"\bdép\b", r"\bsandal\b"]),
    ("socks", "Tất / Vớ", [r"\bđôi tất\b", r"\btất dài\b", r"\bvớ\b", r"\bsocks\b"]),
    ("bag", "Túi xách / Balo", [r"\btúi đeo\b", r"\btúi xách\b", r"\bbalo\b", r"\bbackpack\b"]),
]

# Mutually exclusive formula / skin-type / ingredient variants (especially critical in skincare & cosmetics)
FORMULA_VARIANTS: List[Tuple[str, str, List[str]]] = [
    ("oily_skin", "Da dầu / Tạo bọt (Oily / Foaming)", [
        r"\bda dầu\b", r"\boily skin\b", r"\bfoaming\b", r"\bkiềm dầu\b", r"\bcho da dầu\b",
    ]),
    ("dry_skin", "Da khô / Dưỡng ẩm sâu (Dry / Hydrating)", [
        r"\bda khô\b", r"\bdry skin\b", r"\bhydrating\b", r"\brất khô\b", r"\bcho da khô\b",
    ]),
    ("acne_sa", "Trị mụn / Salicylic Acid (SA / BHA)", [
        r"\bsa smoothing\b", r"\bsalicylic\b", r"\bblemish\b", r"\btrị mụn\b", r"\bgiảm mụn\b", r"\bda mụn\b",
    ]),
    ("retinol", "Retinol / Tái tạo", [r"\bretinol\b", r"\bresurfacing\b"]),
    ("vit_c", "Vitamin C / Làm sáng", [r"\bvitamin c\b", r"\bniacinamide\b", r"\btrắng da\b"]),
    # Lip balm sub-lines (Mediheal Pantenolips & similar multi-variant tubes)
    ("var_healbalm", "Phiên bản Healbalm (tuýp đỏ/xanh)", [r"\bhealbalm\b"]),
    ("var_healssence_coral", "Phiên bản Healssence Coral (cam)", [r"\bhealssence\s+coral\b", r"\bcoral\b"]),
    ("var_healssence", "Phiên bản Healssence (tuýp hồng)", [r"\bhealssence\b(?!\s+coral)"]),
    ("var_berry_pink", "Phiên bản Berry Pink", [r"\bberry\s+pink\b"]),
]

VARIANT_TAG_RE = re.compile(r"\[\s*phân loại\s*:\s*([^\]]+)\]", re.IGNORECASE)

# Explicit color words in product titles
COLOR_FAMILIES: List[Tuple[str, str, List[str]]] = [
    ("blue", "Xanh dương (Blue)", [r"\bxanh dương\b", r"\bxanh biển\b", r"\bnavy\b", r"\bblue\b"]),
    ("green", "Xanh lá / Xanh ngọc (Green / Teal)", [r"\bxanh lá\b", r"\bxanh ngọc\b", r"\bxanh rêu\b", r"\bgreen\b", r"\bteal\b", r"\bmint\b"]),
    ("red", "Đỏ (Red)", [r"\bmàu đỏ\b", r"\bđỏ đô\b", r"\bred\b"]),
    ("black", "Đen (Black)", [r"\bmàu đen\b", r"\bvỏ đen\b", r"\bblack\b"]),
    ("white", "Trắng (White)", [r"\bmàu trắng\b", r"\bwhite\b"]),
    ("pink", "Hồng (Pink)", [r"\bmàu hồng\b", r"\bpink\b"]),
    ("yellow", "Vàng (Yellow)", [r"\bmàu vàng\b", r"\byellow\b"]),
    ("purple", "Tím (Purple)", [r"\bmàu tím\b", r"\bpurple\b"]),
    ("brown", "Nâu (Brown)", [r"\bmàu nâu\b", r"\bbrown\b"]),
]

# Numeric spec regexes (normalized to canonical units)
SPEC_PATTERNS: List[Tuple[str, str, str, float]] = [
    ("volume_ml", "Dung tích", r"\b(\d+(?:[.,]\d+)?)\s*(ml)\b", 1.0),
    ("volume_ml", "Dung tích", r"\b(\d+(?:[.,]\d+)?)\s*(l|lít|lit)\b", 1000.0),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(g|gr|gam)\b", 1.0),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(kg)\b", 1000.0),
    ("storage_gb", "Bộ nhớ", r"\b(\d+)\s*(gb)\b", 1.0),
    ("storage_gb", "Bộ nhớ", r"\b(\d+)\s*(tb)\b", 1024.0),
    ("power_w", "Công suất", r"\b(\d+)\s*(w)\b", 1.0),
]

# Model code pattern (e.g. SHD6011, ST20, S24, P20, D110) — requires letters+digits
MODEL_CODE_RE = re.compile(r"\b([a-z]{1,4})[- ]?(\d{2,5}[a-z]?)\b")
IGNORE_CODE_PREFIXES = {"ml", "kg", "cm", "mm", "gb", "tb", "hz", "mah", "spf", "pa", "uv", "hd", "ip", "v", "k", "x"}


def extract_text_attributes(title: str) -> Dict[str, Any]:
    s = _norm(title)
    if not s or len(s) < 4:
        return {"empty": True, "types": [], "type_labels": {}, "variants": [], "variant_labels": {}, "colors": [], "color_labels": {}, "specs": {}, "models": {}}

    types: List[str] = []
    type_labels: Dict[str, str] = {}
    for key, label, pats in PRODUCT_TYPES:
        if any(re.search(p, s) for p in pats):
            types.append(key)
            type_labels[key] = label

    variants: List[str] = []
    variant_labels: Dict[str, str] = {}
    for key, label, pats in FORMULA_VARIANTS:
        if any(re.search(p, s) for p in pats):
            variants.append(key)
            variant_labels[key] = label

    colors: List[str] = []
    color_labels: Dict[str, str] = {}
    for key, label, pats in COLOR_FAMILIES:
        if any(re.search(p, s) for p in pats):
            colors.append(key)
            color_labels[key] = label

    specs: Dict[str, Tuple[str, Set[float]]] = {}
    for spec_key, spec_label, pat, mult in SPEC_PATTERNS:
        vals: Set[float] = set()
        for m in re.finditer(pat, s):
            try:
                v = float(m.group(1).replace(",", ".")) * mult
                if v > 0:
                    vals.add(round(v, 2))
            except ValueError:
                continue
        if vals:
            if spec_key in specs:
                specs[spec_key][1].update(vals)
            else:
                specs[spec_key] = (spec_label, vals)

    models: Dict[str, Set[str]] = {}
    for m in MODEL_CODE_RE.finditer(s):
        pref, num = m.group(1), m.group(2)
        if pref in IGNORE_CODE_PREFIXES or len(pref + num) < 4:
            continue
        # Ignore dates/vouchers like 12/12 or 100k
        if pref in {"thang", "ngay", "don", "loai", "size", "co", "set", "hop", "goi"}:
            continue
        models.setdefault(pref, set()).add(f"{pref.upper()}{num.upper()}")

    # If a specific sub-function like LipScrub or Sleeping Mask is explicitly present,
    # remove generic parent label 'lip_balm' so multi-variant listings don't falsely overlap!
    if ("lip_scrub" in types or "sleeping_mask" in types) and "lip_balm" in types:
        types = [t for t in types if t != "lip_balm"]
        type_labels.pop("lip_balm", None)
    if "sleeping_mask" in types and "sheet_mask" in types:
        types = [t for t in types if t != "sheet_mask"]
        type_labels.pop("sheet_mask", None)

    var_tag_m = VARIANT_TAG_RE.search(title or "")
    variant_tag = _norm(var_tag_m.group(1)) if var_tag_m else ""

    return {
        "empty": False,
        "types": types,
        "type_labels": type_labels,
        "variants": variants,
        "variant_labels": variant_labels,
        "variant_tag": variant_tag,
        "colors": colors,
        "color_labels": color_labels,
        "specs": {k: (lbl, sorted(vs)) for k, (lbl, vs) in specs.items()},
        "models": {k: sorted(vs) for k, vs in models.items()},
    }


def extract_packaging_color_bands(img: Optional[Image.Image]) -> Dict[str, float]:
    """Measure key chromatic color-band ratios inside the central product region (excluding outer banners)."""
    if img is None:
        return {}
    im = img.convert("RGB")
    w, h = im.size
    # Focus on core product area (avoiding outer 14% marketplace sale frames)
    crop = im.crop((int(w * 0.12), int(h * 0.16), max(1, int(w * 0.88)), max(1, int(h * 0.88))))
    crop = crop.resize((128, 128), Image.Resampling.BILINEAR)
    hsv = np.asarray(crop.convert("HSV"), dtype=np.float32)
    H = hsv[:, :, 0] * (360.0 / 255.0)
    S = hsv[:, :, 1] / 255.0
    V = hsv[:, :, 2] / 255.0

    # Check if image is missing / gray placeholder
    if float(np.std(hsv[:, :, 2])) < 4.0:
        return {}

    chroma = (S > 0.24) & (V > 0.22) & (V < 0.96)
    total = float(chroma.size)
    bands = {
        "red_orange": float((chroma & ((H < 35) | (H >= 335))).sum()) / total,
        "yellow": float((chroma & (H >= 35) & (H < 75)).sum()) / total,
        "green_teal": float((chroma & (H >= 80) & (H < 176)).sum()) / total,
        "blue": float((chroma & (H >= 182) & (H < 252)).sum()) / total,
        "purple_pink": float((chroma & (H >= 260) & (H < 335)).sum()) / total,
    }
    return {k: round(v, 4) for k, v in bands.items()}


def match_sub_variant(
    title_parent: str,
    variants_parent: List[str],
    title_single: str,
) -> Optional[Dict[str, str]]:
    """If a multi-option listing (e.g. Mediheal 6-in-1 with ['Healbalm', 'LipScrub', ...])
    is compared against a single-SKU listing ('Tẩy Tế Bào Chết Môi Mediheal Pantenolips Scrub'),
    check whether one of the parent's selectable options matches the single SKU."""
    if not variants_parent:
        return None
    a_single = extract_text_attributes(title_single)
    if a_single["empty"]:
        return None
    single_types = set(a_single["types"])
    single_vars = set(a_single["variants"])
    single_norm = _norm(title_single)

    best_var: Optional[str] = None
    best_score = 0
    for v in variants_parent:
        v_clean = str(v or "").strip()
        if not v_clean:
            continue
        av = extract_text_attributes(f"{title_parent} [Phân loại: {v_clean}]")
        v_types = set(av["types"])
        v_vars = set(av["variants"])
        v_norm = _norm(v_clean)

        score = 0
        # Exact sub-type match (e.g. LipScrub -> lip_scrub matches Tẩy tế bào chết môi Scrub -> lip_scrub)
        if single_types and (single_types & v_types):
            score += 4
        # Exact sub-variant line match (e.g. Healbalm, Healssence Coral, Berry Pink)
        if single_vars and (single_vars & v_vars):
            score += 3
        # Direct token overlap between option label and single title (ignoring generic words like "mới", "bao bì cũ")
        v_tokens = [w for w in v_norm.split() if len(w) >= 3 and w not in {"mới", "moi", "bao", "bì", "cũ", "cu", "bản", "ban", "loại"}]
        if v_tokens and any(tok in single_norm for tok in v_tokens):
            score += 2
        if score > best_score:
            best_score = score
            best_var = v_clean

    if best_var and best_score >= 3:
        return {
            "variant": best_var,
            "reason": f"Trang nhiều phân loại có chứa lựa chọn \"{best_var}\" tương ứng với sản phẩm lẻ",
        }
    return None


def verify_sku_consistency(
    title_a: str,
    title_b: str,
    img_a: Optional[Image.Image] = None,
    img_b: Optional[Image.Image] = None,
    cos_txt: Optional[float] = None,
    variants_a: Optional[List[str]] = None,
    variants_b: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compare fine-grained SKU attributes & packaging color signals between Product A and Product B.

    Supports parent–variant listings: when one side is a multi-option listing (with selectable
    variants like Mediheal's 8 options) and the other is a single-SKU listing, automatically checks
    whether any available sub-variant matches before raising a product-type conflict.
    """
    # Check Parent–Variant sub-SKU resolution first (only if user didn't already lock a conflicting [Phân loại:])
    matched_variant: Optional[Dict[str, str]] = None
    eff_title_a = title_a
    eff_title_b = title_b

    if variants_a and not VARIANT_TAG_RE.search(title_a or ""):
        mv = match_sub_variant(title_a, variants_a, title_b)
        if mv:
            matched_variant = {"side": "A", **mv}
            eff_title_a = f"{title_a} [Phân loại: {mv['variant']}]"
    if not matched_variant and variants_b and not VARIANT_TAG_RE.search(title_b or ""):
        mv = match_sub_variant(title_b, variants_b, title_a)
        if mv:
            matched_variant = {"side": "B", **mv}
            eff_title_b = f"{title_b} [Phân loại: {mv['variant']}]"

    aa = extract_text_attributes(eff_title_a)
    ab = extract_text_attributes(eff_title_b)

    conflicts: List[Dict[str, str]] = []
    matches: List[str] = []
    penalty = 0.0
    if matched_variant:
        matches.append(f"Khớp phân loại con (phía {matched_variant['side']}): {matched_variant['variant']}")

    # Only compare text attributes when BOTH titles are present (noise-safe for missing-text mode!)
    if not aa["empty"] and not ab["empty"]:
        # 1. Primary Product Type / Function Contradiction (e.g. Lotion vs Cleanser, Shampoo vs Conditioner)
        set_ta, set_tb = set(aa["types"]), set(ab["types"])
        if set_ta and set_tb:
            overlap = set_ta & set_tb
            if not overlap:
                lbl_a = " / ".join(aa["type_labels"][k] for k in aa["types"][:2])
                lbl_b = " / ".join(ab["type_labels"][k] for k in ab["types"][:2])
                conflicts.append({
                    "code": "product_type",
                    "severity": "high",
                    "title": "Khác loại sản phẩm / công dụng",
                    "detail": f"A: {lbl_a} ≠ B: {lbl_b}",
                })
                penalty = max(penalty, 0.86)
            else:
                lbl = aa["type_labels"][next(iter(overlap))]
                matches.append(f"Cùng nhóm: {lbl}")

        # 2. Formula / Skin-type / Active-ingredient Variant Contradiction (Oily vs Dry, SA vs Moisturizing)
        set_va, set_vb = set(aa["variants"]), set(ab["variants"])
        if set_va and set_vb and not (set_va & set_vb):
            lbl_a = aa["variant_labels"][aa["variants"][0]]
            lbl_b = ab["variant_labels"][ab["variants"][0]]
            conflicts.append({
                "code": "formula_variant",
                "severity": "high",
                "title": "Khác công thức / loại da / thành phần",
                "detail": f"A: {lbl_a} ≠ B: {lbl_b}",
            })
            penalty = max(penalty, 0.78)

        # 2b. Explicit Shopee/Lazada Selected Variant Tag Contradiction ([Phân loại: X] vs [Phân loại: Y])
        vta, vtb = aa.get("variant_tag", ""), ab.get("variant_tag", "")
        if vta and vtb and vta != vtb and (vta not in vtb and vtb not in vta):
            conflicts.append({
                "code": "selected_variant",
                "severity": "high",
                "title": "Khác phân loại hàng (Loại đã chọn)",
                "detail": f"A: {vta} ≠ B: {vtb}",
            })
            penalty = max(penalty, 0.80)

        # 3. Numeric Specs (Volume ml/L, Weight g/kg, Storage GB/TB, Power W)
        for sk in set(aa["specs"].keys()) & set(ab["specs"].keys()):
            lbl, vals_a = aa["specs"][sk]
            _, vals_b = ab["specs"][sk]
            # Check if any value overlaps within 10%
            overlapped = any(
                abs(va - vb) / max(va, vb, 1e-6) <= 0.10 for va in vals_a for vb in vals_b
            )
            if not overlapped:
                va_str = ", ".join(f"{v:g}" for v in vals_a)
                vb_str = ", ".join(f"{v:g}" for v in vals_b)
                unit = sk.split("_")[-1].upper()
                conflicts.append({
                    "code": f"spec_{sk}",
                    "severity": "high",
                    "title": f"Khác {lbl.lower()}",
                    "detail": f"A: {va_str} {unit} ≠ B: {vb_str} {unit}",
                })
                penalty = max(penalty, 0.72)
            else:
                unit = sk.split("_")[-1].upper()
                matches.append(f"Cùng {lbl.lower()}: {vals_a[0]:g} {unit}")

        # 4. Same-prefix Model Code Contradiction (e.g. SHD6011 vs SHD6860, ST20 vs ST28)
        for pref in set(aa["models"].keys()) & set(ab["models"].keys()):
            ma, mb = set(aa["models"][pref]), set(ab["models"][pref])
            if not (ma & mb):
                conflicts.append({
                    "code": "model_code",
                    "severity": "high",
                    "title": "Khác mã model / phân loại SKU",
                    "detail": f"A: {', '.join(sorted(ma))} ≠ B: {', '.join(sorted(mb))}",
                })
                penalty = max(penalty, 0.80)

        # 5. Explicit Color Keyword Contradiction
        set_ca, set_cb = set(aa["colors"]), set(ab["colors"])
        if set_ca and set_cb and not (set_ca & set_cb):
            lbl_a = aa["color_labels"][aa["colors"][0]]
            lbl_b = ab["color_labels"][ab["colors"][0]]
            conflicts.append({
                "code": "color_text",
                "severity": "medium",
                "title": "Khác màu sắc ghi trong tiêu đề",
                "detail": f"A: {lbl_a} ≠ B: {lbl_b}",
            })
            penalty = max(penalty, 0.65)

    # 6. Packaging Chromatic Band Cue (detects distinct green/teal vs non-green bottle accent!)
    color_note = ""
    bands_a = extract_packaging_color_bands(img_a)
    bands_b = extract_packaging_color_bands(img_b)
    if bands_a and bands_b:
        ga, gb = bands_a.get("green_teal", 0.0), bands_b.get("green_teal", 0.0)
        # Significant teal/green accent present on one bottle (>=2.5%) and nearly absent on the other (<1.0%)
        if (gb >= 0.025 and ga <= 0.010 and gb / max(ga, 0.001) >= 5.0) or (
            ga >= 0.025 and gb <= 0.010 and ga / max(gb, 0.001) >= 5.0
        ):
            color_note = (
                f"Phát hiện chênh lệch mảng màu xanh lá/ngọc trên bao bì "
                f"(A: {ga*100:.1f}% vs B: {gb*100:.1f}%)"
            )
            # When combined with low text cosine OR an existing text attribute conflict, reinforce!
            if conflicts or (cos_txt is not None and cos_txt < 0.55 and not aa["empty"] and not ab["empty"]):
                conflicts.append({
                    "code": "packaging_color",
                    "severity": "medium",
                    "title": "Khác màu nhận diện bao bì",
                    "detail": color_note,
                })
                penalty = max(penalty, 0.74)

    return {
        "has_conflict": len(conflicts) > 0,
        "penalty": round(float(penalty), 3),
        "conflicts": conflicts,
        "matches": matches,
        "matched_variant": matched_variant,
        "effective_title_a": eff_title_a,
        "effective_title_b": eff_title_b,
        "color_note": color_note,
        "bands_a": bands_a,
        "bands_b": bands_b,
    }


def apply_sku_calibration(neural_prob: float, audit: Dict[str, Any]) -> float:
    """Combine neural NAM-PM probability with Stage 3 fine-grained SKU contradiction audit."""
    if not audit.get("has_conflict"):
        return float(neural_prob)
    pen = float(audit.get("penalty", 0.0))
    # Dampen smoothly while preserving relative ranking: e.g. 0.99 * (1 - 0.86) = 0.138
    return round(float(neural_prob) * (1.0 - pen), 4)
