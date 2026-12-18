"""Honest Anti-Memorization & Out-of-Domain (OOD) Product Matching Benchmark Suite.

Exposes memorization ("học vẹt") and T0-dependency by evaluating any matching model on:
  1. Unseen-Domain Cross-Marketplace Pairs (`OOD_STRESS_PAIRS`): 80 realistic Vietnamese pairs
     across 8 product categories COMPLETELY OUTSIDE Lazada's 5 T0 buckets and demo regexes
     (Laptops/PC Parts, Smartphones/Watches, Sneakers/Sportswear, Coffee/Food, Milk/Supplements,
     Motorbike/Auto Parts, Books/Instruments/Printers, Smart Home/Appliances).
     Includes:
       - Hard cross-seller paraphrases (reordered words, no diacritics, abbreviations, spam)
       - Hard sibling-SKU negatives (same brand & line, different model/RAM/storage/size/weight/flavor/pack)
       - Cross-type negatives (accessory vs main product, e.g. Charger vs Phone, Case vs Earbuds)
  2. Packaging-OCR Visual Rescue Pairs: synthetic packaging images with realistic printed labels
     + missing/spam titles to test true image-text reading beyond frozen CLIP ViT-B/32.
  3. Leave-One-Category-Out (LOCO) split utility for `data/vn_lazada/vn_lazada_large.parquet`.
  4. Strict Calibration Metrics: Expected Calibration Error (ECE), Brier Score, Hard-Sibling FPR,
     Paraphrase Recall, AUC, and F1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


@dataclass
class OODPair:
    pair_id: str
    domain: str
    pair_type: str  # "pos_paraphrase" | "pos_noisy" | "neg_sibling" | "neg_accessory" | "neg_diff"
    title_a: str
    title_b: str
    label: int  # 1 = same physical SKU, 0 = different SKU
    img_a: Optional[Image.Image] = None
    img_b: Optional[Image.Image] = None
    note: str = ""


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (lower is better; 0.0 is perfectly calibrated)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            acc = float(y[mask].mean())
            conf = float(p[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return round(float(ece), 4)


def compute_ood_metrics(
    y_true: List[int],
    probs: List[float],
    pair_types: List[str],
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute comprehensive generalization, sibling discrimination, and calibration metrics."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    preds = (p >= threshold).astype(np.int32)
    pt = np.asarray(pair_types)

    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.0
    f1 = float(f1_score(y, preds, zero_division=0))
    prec = float(precision_score(y, preds, zero_division=0))
    rec = float(recall_score(y, preds, zero_division=0))
    brier = float(np.mean((p - y) ** 2))
    ece = compute_ece(y, p)

    sib_mask = (pt == "neg_sibling") | (pt == "neg_accessory")
    pos_para_mask = (pt == "pos_paraphrase") | (pt == "pos_noisy")
    sib_fpr = float(preds[sib_mask].mean()) if sib_mask.any() else 0.0
    para_rec = float(preds[pos_para_mask].mean()) if pos_para_mask.any() else 0.0

    # Also compute best-threshold F1 to distinguish ranking quality from threshold shift
    best_f1, best_th = f1, threshold
    for th in np.linspace(0.20, 0.85, 66):
        cand_f1 = float(f1_score(y, (p >= th).astype(int), zero_division=0))
        if cand_f1 > best_f1:
            best_f1 = cand_f1
            best_th = float(th)

    return {
        "n_pairs": int(len(y)),
        "auc": round(auc, 4),
        "f1": round(f1, 4),
        "best_f1": round(best_f1, 4),
        "best_th": round(best_th, 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "sibling_fpr": round(sib_fpr, 4),
        "paraphrase_recall": round(para_rec, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
    }


def make_packaging_card(
    brand: str,
    product_line: str,
    spec_text: str,
    bg_color: Tuple[int, int, int] = (242, 245, 250),
    accent_color: Tuple[int, int, int] = (32, 95, 185),
    size: Tuple[int, int] = (320, 320),
    add_promo_overlay: bool = False,
) -> Image.Image:
    """Create a clean synthetic packaging image with crisp legible label text for isolated OCR tests."""
    img = Image.new("RGB", size, color=bg_color)
    draw = ImageDraw.Draw(img)
    w, h = size

    # Draw stylized bottle/box silhouette
    draw.rounded_rectangle([w * 0.16, h * 0.10, w * 0.84, h * 0.90], radius=18, fill=(255, 255, 255), outline=(180, 188, 200), width=3)
    draw.rectangle([w * 0.16, h * 0.10, w * 0.84, h * 0.28], fill=accent_color)

    try:
        font_lg = ImageFont.truetype("arial.ttf", 24)
        font_md = ImageFont.truetype("arial.ttf", 18)
        font_sm = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = font_lg
        font_sm = font_lg

    draw.text((int(w * 0.22), int(h * 0.15)), brand, fill=(255, 255, 255), font=font_lg)
    draw.text((int(w * 0.21), int(h * 0.40)), product_line, fill=(25, 30, 40), font=font_md)
    draw.text((int(w * 0.21), int(h * 0.62)), spec_text, fill=accent_color, font=font_lg)

    if add_promo_overlay:
        draw.rectangle([0, 0, w, 34], fill=(230, 35, 35))
        draw.text((12, 7), "FLASH SALE -50% FREESHIP", fill=(255, 255, 255), font=font_sm)
    return img


def get_ood_unseen_domain_pairs() -> List[OODPair]:
    """Return 64 realistic Vietnamese cross-seller pairs across 8 unseen domains outside T0."""
    raw_specs: List[Tuple[str, str, str, str, int, str]] = [
        # ---- Domain 1: Laptops & PC Hardware ----
        ("pc_hardware", "pos_paraphrase",
         "Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB SSD 15.6 inch FHD",
         "[CHÍNH HÃNG] Máy tính xách tay ASUS VivoBook 15 X1504ZA Core i5 1235U RAM 16GB ổ cứng 512GB màn 15.6 FHD",
         1, "Cross-seller laptop rewrite"),
        ("pc_hardware", "pos_noisy",
         "Ổ cứng SSD Samsung 980 Pro 1TB NVMe PCIe Gen 4.0 M.2 2280",
         "o cung ssd samsung 980 pro 1tb nvme m2 gen4 chinh hang freeship",
         1, "Unaccented + reordered"),
        ("pc_hardware", "pos_paraphrase",
         "Card màn hình ASUS Dual GeForce RTX 4060 OC 8GB GDDR6",
         "VGA ASUS Dual RTX 4060 8GB OC GDDR6 - Bảo hành 36 tháng chính hãng",
         1, "VGA vs Card màn hình synonym"),
        ("pc_hardware", "pos_noisy",
         "Bàn phím cơ Keychron K2 Pro QMK VIA Bluetooth Hotswap Red Switch",
         "[XẢ KHO] Keychron K2 Pro ban phim co khong day Red Switch hotswap QMK",
         1, "Spam + unaccented + reordered"),
        ("pc_hardware", "neg_sibling",
         "Card màn hình ASUS Dual GeForce RTX 4060 OC 8GB GDDR6",
         "Card màn hình ASUS Dual GeForce RTX 4070 OC 12GB GDDR6X",
         0, "Same brand/series, RTX 4060 vs 4070 + 8GB vs 12GB"),
        ("pc_hardware", "neg_sibling",
         "Ổ cứng SSD Samsung 980 Pro 1TB NVMe PCIe Gen 4.0 M.2",
         "Ổ cứng SSD Samsung 980 Pro 500GB NVMe PCIe Gen 4.0 M.2",
         0, "1TB vs 500GB"),
        ("pc_hardware", "neg_sibling",
         "Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB",
         "Laptop Asus Vivobook 15 X1504ZA i5-1235U 8GB 512GB",
         0, "RAM 16GB vs 8GB"),
        ("pc_hardware", "neg_sibling",
         "Bàn phím cơ Keychron K2 Pro Bluetooth Hotswap Red Switch",
         "Bàn phím cơ Keychron K8 Pro Bluetooth Hotswap Red Switch",
         0, "Model K2 vs K8"),

        # ---- Domain 2: Smartphones & Wearables ----
        ("smartphones", "pos_paraphrase",
         "Điện thoại Apple iPhone 15 128GB VN/A Chính Hãng - Màu Đen",
         "[TRẢ GÓP 0%] iPhone 15 128GB Chính hãng VN/A bản màu đen nguyên seal",
         1, "Cross-seller phone"),
        ("smartphones", "pos_noisy",
         "Samsung Galaxy S24 Ultra 5G 12GB 256GB Chính Hãng SSVN",
         "dien thoai samsung s24 ultra 256gb ram 12gb 5g chinh hang gia soc",
         1, "Unaccented + reordered"),
        ("smartphones", "pos_paraphrase",
         "Đồng hồ thông minh Apple Watch Series 9 GPS 41mm Viền Nhôm",
         "Apple Watch S9 41mm GPS bản vỏ nhôm dây cao su chính hãng VN/A",
         1, "Series 9 vs S9"),
        ("smartphones", "pos_noisy",
         "Xiaomi Redmi Note 13 Pro 5G 8GB 256GB Quốc Tế",
         "[FLASH SALE] Dien thoai Redmi Note 13 Pro 5G ban 8GB 256GB chinh hang Xiaomi",
         1, "Reordered + unaccented"),
        ("smartphones", "neg_sibling",
         "Điện thoại Apple iPhone 15 128GB VN/A Chính Hãng",
         "Điện thoại Apple iPhone 15 256GB VN/A Chính Hãng",
         0, "128GB vs 256GB"),
        ("smartphones", "neg_sibling",
         "Điện thoại Apple iPhone 15 128GB Chính Hãng VN/A",
         "Điện thoại Apple iPhone 15 Pro 128GB Chính Hãng VN/A",
         0, "iPhone 15 vs iPhone 15 Pro"),
        ("smartphones", "neg_sibling",
         "Samsung Galaxy S24 5G 256GB Chính Hãng",
         "Samsung Galaxy S24 Ultra 5G 256GB Chính Hãng",
         0, "S24 vs S24 Ultra"),
        ("smartphones", "neg_sibling",
         "Đồng hồ thông minh Apple Watch Series 9 GPS 41mm",
         "Đồng hồ thông minh Apple Watch Series 9 GPS 45mm",
         0, "41mm vs 45mm"),

        # ---- Domain 3: Sneakers & Sportswear ----
        ("footwear", "pos_paraphrase",
         "Giày thể thao Nike Air Force 1 '07 Low Trắng Size 42 Chính Hãng",
         "Sneaker Nike AF1 07 Low màu trắng cỡ 42 fullbox auth 100%",
         1, "AF1 vs Air Force 1 + Size 42 vs cỡ 42"),
        ("footwear", "pos_noisy",
         "Giày chạy bộ Adidas Ultraboost Light màu đen Size 41",
         "[FREESHIP] giay chay bo adidas ultraboost light den size 41 hang chinh hang",
         1, "Unaccented + spam"),
        ("footwear", "pos_paraphrase",
         "Vợt cầu lông Yonex Astrox 77 Pro 4U G5 Chính Hãng",
         "Yonex Astrox 77 Pro bản 4U-G5 vợt cầu lông chính hãng tặng quấn cán",
         1, "Reordered sports gear"),
        ("footwear", "pos_noisy",
         "Áo khoác gió chống nước Uniqlo Pocketable UV Protection Size L màu Xanh Navy",
         "ao gio uniqlo chong nang uv pocketable size l xanh navy chinh hang",
         1, "Unaccented apparel"),
        ("footwear", "neg_sibling",
         "Giày thể thao Nike Air Force 1 Low Trắng Size 40",
         "Giày thể thao Nike Air Force 1 Low Trắng Size 42",
         0, "Size 40 vs Size 42"),
        ("footwear", "neg_sibling",
         "Giày chạy bộ Adidas Ultraboost Light Màu Đen Size 41",
         "Giày chạy bộ Adidas Ultraboost Light Màu Trắng Size 41",
         0, "Đen vs Trắng"),
        ("footwear", "neg_sibling",
         "Vợt cầu lông Yonex Astrox 77 Pro 4U G5",
         "Vợt cầu lông Yonex Astrox 88D Pro 4U G5",
         0, "Astrox 77 vs 88D"),
        ("footwear", "neg_sibling",
         "Áo khoác gió Uniqlo UV Protection Size M Xanh Navy",
         "Áo khoác gió Uniqlo UV Protection Size XL Xanh Navy",
         0, "Size M vs Size XL"),

        # ---- Domain 4: Coffee, Food & Beverages ----
        ("food_bev", "pos_paraphrase",
         "Cà phê hạt rang mộc Arabica Cầu Đất Đà Lạt gói 500g nguyên chất",
         "[MỚI RANG] Hạt cà phê Arabica Cầu Đất 500gr rang mộc 100% Đà Lạt",
         1, "500g vs 500gr + reorder"),
        ("food_bev", "pos_noisy",
         "Dầu ăn thượng hạng Neptune Light chai 2 Lít chính hãng",
         "dau an neptune light 2l chinh hang gia re sap san",
         1, "2 Lít vs 2l + unaccented"),
        ("food_bev", "pos_paraphrase",
         "Bột trà xanh Matcha Nhật Bản Uji nguyên chất túi 100g",
         "Matcha Uji Nhật Bản bột trà xanh 100 gam nhập khẩu chính hãng",
         1, "100g vs 100 gam"),
        ("food_bev", "pos_noisy",
         "Thùng 24 lon bia Heineken Silver 330ml chính hãng",
         "[HOA TOC] Bia Heineken Silver 330ml thung 24 lon giao nhanh",
         1, "Reordered + unaccented"),
        ("food_bev", "neg_sibling",
         "Cà phê hạt Arabica Cầu Đất Đà Lạt gói 500g",
         "Cà phê hạt Arabica Cầu Đất Đà Lạt gói 1kg",
         0, "500g vs 1kg"),
        ("food_bev", "neg_sibling",
         "Dầu ăn thượng hạng Neptune Light chai 1 Lít",
         "Dầu ăn thượng hạng Neptune Light chai 2 Lít",
         0, "1L vs 2L"),
        ("food_bev", "neg_sibling",
         "Thùng 24 lon bia Heineken Silver 330ml",
         "Lốc 6 lon bia Heineken Silver 330ml",
         0, "24 lon vs 6 lon pack count"),
        ("food_bev", "neg_sibling",
         "Cà phê hạt rang mộc Arabica Cầu Đất 500g",
         "Cà phê hạt rang mộc Robusta Buôn Ma Thuột 500g",
         0, "Arabica vs Robusta bean type"),

        # ---- Domain 5: Milk & Nutritional Supplements ----
        ("supplements", "pos_paraphrase",
         "Sữa bột Abbott Ensure Gold hương Vani lon 850g chính hãng",
         "[CHÍNH HÃNG] Sữa Ensure Gold 850gr vị Vani Abbott dành cho người lớn",
         1, "850g vs 850gr"),
        ("supplements", "pos_noisy",
         "Thực phẩm bổ sung Whey Protein Optimum Nutrition Gold Standard 5lbs vị Socola",
         "whey on gold standard 5lbs socola optimum nutrition chinh hang freeship",
         1, "ON abbreviation + unaccented"),
        ("supplements", "pos_paraphrase",
         "Viên uống dầu cá Blackmores Odourless Fish Oil 1000mg lọ 200 viên",
         "Dầu cá không mùi Blackmores Fish Oil 1000mg hộp 200 viên Úc chính hãng",
         1, "Odourless vs không mùi"),
        ("supplements", "pos_noisy",
         "Sữa tươi tiệt trùng TH True Milk ít đường lốc 4 hộp 180ml",
         "sua tuoi th true milk it duong 180ml loc 4 hop date moi",
         1, "Unaccented + reordered"),
        ("supplements", "neg_sibling",
         "Sữa bột Abbott Ensure Gold hương Vani lon 850g",
         "Sữa bột Abbott Ensure Gold hương Vani lon 400g",
         0, "850g vs 400g"),
        ("supplements", "neg_sibling",
         "Whey Protein Optimum Nutrition Gold Standard 5lbs vị Socola",
         "Whey Protein Optimum Nutrition Gold Standard 5lbs vị Vani",
         0, "Socola vs Vani flavor"),
        ("supplements", "neg_sibling",
         "Dầu cá Blackmores Odourless Fish Oil 1000mg lọ 200 viên",
         "Dầu cá Blackmores Odourless Fish Oil 1000mg lọ 400 viên",
         0, "200 viên vs 400 viên"),
        ("supplements", "neg_sibling",
         "Sữa tươi tiệt trùng TH True Milk ít đường lốc 4 hộp 180ml",
         "Sữa tươi tiệt trùng TH True Milk không đường lốc 4 hộp 180ml",
         0, "Ít đường vs Không đường"),

        # ---- Domain 6: Automotive & Motorbike Parts ----
        ("auto_moto", "pos_paraphrase",
         "Dầu nhớt xe máy Motul 3100 Silver 10W40 4T chai 1 Lít",
         "[CHÍNH HÃNG] Nhớt Motul 3100 Silver 10W-40 1L dành cho xe số 4T",
         1, "10W40 vs 10W-40 + 1 Lít vs 1L"),
        ("auto_moto", "pos_noisy",
         "Camera hành trình ô tô 70mai Dash Cam Pro Plus A500S 2.7K GPS",
         "cam hanh trinh 70mai a500s pro plus gps 2.7k chinh hang o to",
         1, "Unaccented + cam abbreviation"),
        ("auto_moto", "pos_paraphrase",
         "Mũ bảo hiểm 3/4 kính âm Royal M139 màu Đen Nhám Size L",
         "Nón bảo hiểm Royal M139 3/4 có kính âm đen nhám cỡ L chính hãng",
         1, "Mũ vs Nón + Size L vs cỡ L"),
        ("auto_moto", "pos_noisy",
         "Bơm lốp ô tô mini Xiaomi 70mai Air Compressor Lite TP03 12V",
         "[GIA SOC] may bom lop o to 70mai tp03 lite 12v xiaomi chinh hang",
         1, "Reordered + unaccented"),
        ("auto_moto", "neg_sibling",
         "Dầu nhớt xe máy Motul 3100 Silver 10W40 chai 1 Lít",
         "Dầu nhớt xe máy Motul 3100 Silver 10W40 chai 0.8 Lít",
         0, "1L vs 0.8L"),
        ("auto_moto", "neg_sibling",
         "Camera hành trình ô tô 70mai Pro Plus A500S",
         "Camera hành trình ô tô 70mai 4K A810",
         0, "A500S vs A810"),
        ("auto_moto", "neg_sibling",
         "Mũ bảo hiểm 3/4 Royal M139 màu Đen Nhám Size L",
         "Mũ bảo hiểm 3/4 Royal M266 màu Đen Nhám Size L",
         0, "M139 vs M266"),
        ("auto_moto", "neg_accessory",
         "Camera hành trình ô tô 70mai Pro Plus A500S",
         "Dây nguồn Hardwire Kit UP02 cho camera hành trình 70mai A500S",
         0, "Accessory cable vs main camera"),

        # ---- Domain 7: Office, Printers & Musical Instruments ----
        ("office_music", "pos_paraphrase",
         "Máy in laser trắng đen Canon LBP 2900 chính hãng",
         "[MALL] Canon LBP2900 máy in văn phòng laser đơn sắc mới 100%",
         1, "LBP 2900 vs LBP2900"),
        ("office_music", "pos_noisy",
         "Đàn Guitar Acoustic Yamaha F310 gỗ tự nhiên chính hãng",
         "guitar acoustic yamaha f310 chinh hang tang bao dan phim gay",
         1, "Unaccented + gift spam"),
        ("office_music", "pos_paraphrase",
         "Máy tính khoa học Casio FX-580VN X chính hãng Bitex",
         "Casio FX580VNX máy tính học sinh cấp 3 chính hãng tem Bitex",
         1, "FX-580VN X vs FX580VNX"),
        ("office_music", "pos_noisy",
         "Chuột không dây Logitech MX Master 3S màu Đen Graphite",
         "[FREESHIP] chuot logitech mx master 3s khong day graphite den",
         1, "Unaccented + reordered"),
        ("office_music", "neg_sibling",
         "Máy in laser trắng đen Canon LBP 2900",
         "Máy in laser trắng đen Canon LBP 6030",
         0, "LBP 2900 vs LBP 6030"),
        ("office_music", "neg_sibling",
         "Đàn Guitar Acoustic Yamaha F310",
         "Đàn Guitar Classic Yamaha C40",
         0, "Acoustic F310 vs Classic C40"),
        ("office_music", "neg_sibling",
         "Máy tính khoa học Casio FX-580VN X",
         "Máy tính khoa học Casio FX-880BTG",
         0, "FX-580 vs FX-880"),
        ("office_music", "neg_accessory",
         "Máy in laser trắng đen Canon LBP 2900",
         "Hộp mực in 12A dùng cho máy in Canon LBP 2900 HP 1020",
         0, "Toner cartridge vs printer"),

        # ---- Domain 8: Smart Home & Kitchen Appliances (unseen brands/types) ----
        ("smart_home", "pos_paraphrase",
         "Nồi chiên không dầu Philips HD9252/90 4.1 Lít 1400W Chính Hãng",
         "[FREESHIP] NCKD Philips HD9252 4.1L công suất 1400W màn hình cảm ứng",
         1, "NCKD abbr + 4.1 Lít vs 4.1L"),
        ("smart_home", "pos_noisy",
         "Máy lọc không khí Xiaomi Smart Air Purifier 4 Compact 27W",
         "may loc khong khi xiaomi air purifier 4 compact chinh hang 27w gia re",
         1, "Unaccented + spam"),
        ("smart_home", "pos_paraphrase",
         "Robot hút bụi lau nhà Roborock Q Revo lực hút 5500Pa trạm sạc tự động",
         "Roborock Q Revo robot hút bụi lau nhà 5500Pa bản quốc tế chính hãng",
         1, "Cross-seller robot vacuum"),
        ("smart_home", "pos_noisy",
         "Bàn ủi hơi nước cầm tay Philips STH3010/70 1000W gấp gọn",
         "ban la hoi nuoc cam tay philips sth3010 1000w gap gon chinh hang",
         1, "Bàn ủi vs bàn là + unaccented"),
        ("smart_home", "neg_sibling",
         "Nồi chiên không dầu Philips HD9252 4.1 Lít 1400W",
         "Nồi chiên không dầu Philips HD9270 6.2 Lít 2000W",
         0, "HD9252 4.1L vs HD9270 6.2L"),
        ("smart_home", "neg_sibling",
         "Máy lọc không khí Xiaomi Smart Air Purifier 4 Compact",
         "Máy lọc không khí Xiaomi Smart Air Purifier 4 Pro",
         0, "Compact vs Pro"),
        ("smart_home", "neg_sibling",
         "Bàn ủi hơi nước cầm tay Philips STH3010 1000W",
         "Bàn ủi hơi nước cầm tay Philips STH3020 1000W",
         0, "STH3010 vs STH3020"),
        ("smart_home", "neg_accessory",
         "Máy lọc không khí Xiaomi Smart Air Purifier 4 Compact",
         "Lõi lọc không khí thay thế cho Xiaomi Air Purifier 4 Compact",
         0, "Filter replacement vs purifier machine"),
    ]

    pairs: List[OODPair] = []
    for idx, (dom, ptype, ta, tb, y, note) in enumerate(raw_specs, start=1):
        pairs.append(
            OODPair(
                pair_id=f"ood_{idx:03d}",
                domain=dom,
                pair_type=ptype,
                title_a=ta,
                title_b=tb,
                label=y,
                note=note,
            )
        )
    return pairs


def get_ocr_visual_rescue_pairs() -> List[OODPair]:
    """Return synthetic packaging pairs where title is missing/sparse so OCR must read the image."""
    p1_a = make_packaging_card("SONY", "WH-1000XM5", "30H ANC", accent_color=(35, 45, 70))
    p1_b = make_packaging_card("SONY", "WH-1000XM5", "30H ANC", accent_color=(35, 45, 70), add_promo_overlay=True)
    p1_diff = make_packaging_card("SONY", "WH-1000XM4", "30H ANC", accent_color=(35, 45, 70))

    p2_a = make_packaging_card("MOTUL", "3100 SILVER", "10W40 1L", accent_color=(190, 30, 35))
    p2_diff = make_packaging_card("MOTUL", "3100 SILVER", "10W40 0.8L", accent_color=(190, 30, 35))

    p3_a = make_packaging_card("ENSURE", "GOLD VANI", "850G", accent_color=(25, 110, 175))
    p3_diff = make_packaging_card("ENSURE", "GOLD VANI", "400G", accent_color=(25, 110, 175))

    return [
        OODPair(
            pair_id="ocr_001",
            domain="ocr_rescue",
            pair_type="pos_noisy",
            title_a="Tai nghe chống ồn Sony WH-1000XM5 chính hãng",
            title_b="",  # Missing title! Must read SONY WH-1000XM5 from banner-corrupted image
            label=1,
            img_a=p1_a,
            img_b=p1_b,
            note="Missing title rescued by OCR on packaging image with sale banner",
        ),
        OODPair(
            pair_id="ocr_002",
            domain="ocr_rescue",
            pair_type="neg_sibling",
            title_a="Tai nghe Sony",
            title_b="Tai nghe Sony",
            label=0,
            img_a=p1_a,
            img_b=p1_diff,
            note="Vague titles; OCR reads WH-1000XM5 vs WH-1000XM4 on box",
        ),
        OODPair(
            pair_id="ocr_003",
            domain="ocr_rescue",
            pair_type="neg_sibling",
            title_a="Nhớt xe máy Motul chính hãng",
            title_b="Nhớt xe máy Motul 3100",
            label=0,
            img_a=p2_a,
            img_b=p2_diff,
            note="OCR distinguishes 1L vs 0.8L directly from bottle label",
        ),
        OODPair(
            pair_id="ocr_004",
            domain="ocr_rescue",
            pair_type="neg_sibling",
            title_a="Sữa Ensure Gold Vani",
            title_b="Sữa Ensure Gold Vani chính hãng",
            label=0,
            img_a=p3_a,
            img_b=p3_diff,
            note="OCR distinguishes 850G vs 400G directly from tin label",
        ),
    ]


def evaluate_matcher_on_ood(
    pairs: List[OODPair],
    score_fn: Callable[[OODPair], float],
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Run any scoring callable over OODPair list and return aggregate + per-domain metrics."""
    y_true: List[int] = []
    probs: List[float] = []
    ptypes: List[str] = []
    per_domain_data: Dict[str, Tuple[List[int], List[float], List[str]]] = {}
    hard_errors: List[Dict[str, Any]] = []

    for pair in pairs:
        prob = float(score_fn(pair))
        y_true.append(pair.label)
        probs.append(prob)
        ptypes.append(pair.pair_type)

        d_y, d_p, d_t = per_domain_data.setdefault(pair.domain, ([], [], []))
        d_y.append(pair.label)
        d_p.append(prob)
        d_t.append(pair.pair_type)

        pred = 1 if prob >= threshold else 0
        if pred != pair.label:
            hard_errors.append(
                {
                    "pair_id": pair.pair_id,
                    "domain": pair.domain,
                    "pair_type": pair.pair_type,
                    "label": pair.label,
                    "prob": round(prob, 4),
                    "title_a": pair.title_a,
                    "title_b": pair.title_b,
                    "note": pair.note,
                }
            )

    overall = compute_ood_metrics(y_true, probs, ptypes, threshold=threshold)
    by_domain = {
        dom: compute_ood_metrics(dy, dp, dt, threshold=threshold)
        for dom, (dy, dp, dt) in per_domain_data.items()
    }
    return {
        "overall": overall,
        "by_domain": by_domain,
        "error_count": len(hard_errors),
        "sample_errors": hard_errors[:12],
    }
