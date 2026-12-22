"""Part 3: Domain-Agnostic Fine-Grained SKU Attribute & Structural Conflict Reasoner (v2).

Replaces narrow hardcoded demo regexes with a general cross-domain attribute verification engine
capable of handling unseen Vietnamese/English e-commerce categories without retraining:
  1. Diacritic-invariant canonical parsing (works on accented & unaccented Shopee/Lazada titles).
  2. Universal numeric + unit normalization with multi-value RAM/Storage set verification
     (fixes the classic bug where `16GB 512GB` falsely matched `8GB 512GB` due to 512GB overlap!).
  3. Universal alphanumeric model-code extraction (normalizes split/joined codes like `LBP 2900` == `LBP2900`,
     `FX-580VN X` == `FX580VNX`, strips region suffixes like `HD9252/90` -> `HD9252`, distinguishes
     `RTX 4060` != `RTX 4070`, `A500S` != `A810`, `F310` != `C40`, `WH-1000XM5` != `WH-1000XM4`).
  4. Universal Edition / Tier / Trim detection (`Pro`, `Ultra`, `Max`, `Plus`, `Compact`, `Mini`, `Lite`, `Air`, `SE`, `FE`).
  5. Universal Accessory / Replacement-Part vs Main-Product asymmetry detection (`dùng cho`, `thay thế cho`,
     `hộp mực`, `lõi lọc`, `dây nguồn`, `ốp lưng`, `kính cường lực` vs main device).
  6. Universal Apparel/Footwear size, Pack/Unit count, Flavor/Diet/Variety, and Color verification.
  7. Multi-band HSV Packaging Chromatic Divergence (all 5 color bands, not just CeraVe green_teal!).
  8. OCR-Augmented verification: automatically incorporates text read from packaging images when provided.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from src.noise_engine import strip_vn_diacritics


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFC", (text or "").lower())
    s = re.sub(r"[\[\]\(\)\{\},/|•·\-–—_+*]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_ascii(text: str) -> str:
    s = strip_vn_diacritics(text or "").lower()
    # Keep slash/hyphen cues temporarily for model normalization, strip brackets except content
    s = re.sub(r"[\[\]\(\)\{\},|•·–—_+*]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Broad cross-domain primary product-type taxonomy (ASCII / diacritic-free patterns!)
PRODUCT_TYPES: List[Tuple[str, str, List[str]]] = [
    # Cosmetics & Skincare
    ("cleanser", "Sữa rửa mặt / Cleanser", [
        r"\bsua rua mat\b", r"\bgel rua mat\b", r"\bbot rua mat\b", r"\bnuoc rua mat\b", r"\bsrm\b",
        r"\bfacial cleanser\b", r"\bfoaming cleanser\b", r"\bhydrating cleanser\b",
        r"\bcleansing gel\b", r"\bcleansing foam\b", r"\bface wash\b", r"\bcleanser\b",
    ]),
    ("moisturizer", "Sữa / Kem dưỡng ẩm (Lotion / Cream)", [
        r"\bsua duong am\b", r"\bsua duong the\b", r"\bkem duong am\b", r"\bkem duong da\b",
        r"\bduong am toan than\b", r"\bmoisturiz\w*\s+lotion\b", r"\bmoisturiz\w*\s+cream\b",
        r"\bdaily moisturiz\w*\b", r"\bbody lotion\b", r"\blotion\b", r"\bmoisturizer\b",
    ]),
    ("sunscreen", "Kem chống nắng (Sunscreen)", [
        r"\bkem chong nang\b", r"\bsua chong nang\b", r"\bgel chong nang\b", r"\bxit chong nang\b",
        r"\bkcn\b", r"\bsunscreen\b", r"\bsunblock\b", r"\bsun cream\b",
    ]),
    ("serum", "Tinh chất / Serum", [r"\bserum\b", r"\btinh chat\b", r"\bampoule\b", r"\bessence\b"]),
    ("toner", "Nước hoa hồng / Toner", [r"\btoner\b", r"\bnuoc hoa hong\b", r"\bnuoc can bang\b"]),
    ("makeup_remover", "Tẩy trang", [r"\btay trang\b", r"\bmicellar\b", r"\bmakeup remover\b"]),
    ("exfoliant", "Tẩy tế bào chết (Scrub)", [r"\btay te bao chet\b", r"\btay da chet\b", r"\bexfoliat\w*\b", r"\bscrub\b"]),
    ("shampoo", "Dầu gội (Shampoo)", [r"\bdau goi\b", r"\bgoi dau\b", r"\bdry shampoo\b", r"\bshampoo\b"]),
    ("conditioner", "Dầu xả / Kem ủ tóc", [r"\bdau xa\b", r"\bkem xa\b", r"\bu toc\b", r"\bconditioner\b"]),
    ("body_wash", "Sữa tắm", [r"\bsua tam\b", r"\bgel tam\b", r"\bbody wash\b", r"\bshower gel\b"]),
    ("lip_scrub", "Tẩy tế bào chết môi (Lip Scrub)", [r"\btay te bao chet moi\b", r"\btay da chet moi\b", r"\blip\s*scrub\b", r"\bpantenolips\s*scrub\b"]),
    ("sleeping_mask", "Mặt nạ ngủ", [r"\bmat na ngu\b", r"\bsleeping mask\b", r"\blip sleeping\b"]),
    ("sheet_mask", "Mặt nạ", [r"\bmat na giay\b", r"\bmat na thach\b", r"\bmat na duong\b", r"\bmat na\b", r"\bsheet mask\b"]),
    ("toner_pad", "Toner Pad", [r"\btoner pad\b", r"\bpad chuyen biet\b"]),
    ("lip_balm", "Son dưỡng môi", [r"\bson duong moi\b", r"\bson duong\b", r"\bduong moi\b", r"\blip balm\b", r"\bhealbalm\b", r"\bhealssence\b"]),
    ("lipstick", "Son màu / Son thỏi / Son kem", [r"\bson thoi\b", r"\bson kem\b", r"\bson li\b", r"\bson bong\b", r"\blipstick\b", r"\blip tint\b"]),
    ("perfume", "Nước hoa", [r"\bnuoc hoa\b", r"\btinh dau thom\b", r"\bperfume\b", r"\beau de\b"]),
    # Computers, Smartphones & Electronics
    ("laptop", "Laptop / Máy tính xách tay", [r"\blaptop\b", r"\bmay tinh xach tay\b", r"\bmacbook\b", r"\bnotebook\b"]),
    ("gpu", "Card màn hình (GPU/VGA)", [r"\bcard man hinh\b", r"\bcard do hoa\b", r"\bvga\b", r"\bgeforce\b", r"\bradeon\b"]),
    ("ssd", "Ổ cứng SSD / HDD", [r"\bo cung\b", r"\bssd\b", r"\bhdd\b", r"\bnvme\b"]),
    ("keyboard", "Bàn phím", [r"\bban phim\b", r"\bkeyboard\b"]),
    ("mouse", "Chuột máy tính", [r"\bchuot khong day\b", r"\bchuot may tinh\b", r"\bchuot gaming\b", r"\bchuot logitech\b", r"\bmouse\b"]),
    ("smartphone", "Điện thoại (Smartphone)", [r"\bdien thoai\b", r"\bsmartphone\b", r"\biphone\b", r"\bgalaxy s\d+\b", r"\bredmi note\b"]),
    ("smartwatch", "Đồng hồ thông minh", [r"\bdong ho thong minh\b", r"\bapple watch\b", r"\bsmartwatch\b", r"\bgalaxy watch\b"]),
    ("tablet", "Máy tính bảng", [r"\bmay tinh bang\b", r"\btablet\b", r"\bipad\b"]),
    ("earphones", "Tai nghe", [r"\btai nghe\b", r"\bearbuds\b", r"\bheadphone\b", r"\bairpods\b"]),
    ("printer", "Máy in", [r"\bmay in\b", r"\bprinter\b"]),
    ("calculator", "Máy tính khoa học", [r"\bmay tinh khoa hoc\b", r"\bmay tinh hoc sinh\b", r"\bmay tinh cam tay\b"]),
    ("dashcam", "Camera hành trình", [r"\bcamera hanh trinh\b", r"\bcam hanh trinh\b", r"\bdash cam\b", r"\bdashcam\b"]),
    ("camera", "Camera", [r"\bcamera\b"]),
    # Home & Kitchen Appliances
    ("air_fryer", "Nồi chiên không dầu", [r"\bnoi chien khong dau\b", r"\bnckd\b", r"\bair fryer\b"]),
    ("air_purifier", "Máy lọc không khí", [r"\bmay loc khong khi\b", r"\bair purifier\b"]),
    ("robot_vacuum", "Robot hút bụi", [r"\brobot hut bui\b", r"\brobot lau nha\b"]),
    ("vacuum", "Máy hút bụi", [r"\bmay hut bui\b", r"\bvacuum\b"]),
    ("steam_iron", "Bàn ủi / Bàn là", [r"\bban ui\b", r"\bban la\b", r"\bsteam iron\b"]),
    ("pan", "Chảo", [r"\bchao\b", r"\bfrying pan\b", r"\bskillet\b"]),
    ("pot", "Nồi", [r"\bnoi inox\b", r"\bnoi nau\b", r"\bnoi lau\b", r"\bnoi mi\b", r"\bnoi com\b"]),
    ("stove", "Bếp điện / Bếp từ / Bếp hồng ngoại", [r"\bbep hong ngoai\b", r"\bbep tu\b", r"\bbep dien\b", r"\bbep gas\b"]),
    ("blender", "Máy xay / Máy ép", [r"\bmay xay\b", r"\bmay ep\b", r"\bblender\b"]),
    # Auto, Sports, Apparel, Food, Supplements, Music
    ("motor_oil", "Dầu nhớt xe", [r"\bdau nhot\b", r"\bnhot xe\b", r"\bnhot motul\b", r"\bmotor oil\b"]),
    ("helmet", "Mũ / Nón bảo hiểm", [r"\bmu bao hiem\b", r"\bnon bao hiem\b", r"\bhelmet\b"]),
    ("tire_pump", "Bơm lốp", [r"\bbom lop\b", r"\bair compressor\b"]),
    ("sneakers", "Giày thể thao / Giày", [r"\bgiay the thao\b", r"\bgiay chay bo\b", r"\bsneaker\b", r"\bgiay\b"]),
    ("badminton_racket", "Vợt cầu lông", [r"\bvot cau long\b", r"\bbadminton\b"]),
    ("guitar", "Đàn Guitar", [r"\bguitar\b", r"\bdan guitar\b"]),
    ("coffee", "Cà phê", [r"\bca phe\b", r"\bcoffee\b"]),
    ("tea", "Trà / Matcha", [r"\btra xanh\b", r"\bmatcha\b", r"\btra\b"]),
    ("cooking_oil", "Dầu ăn", [r"\bdau an\b", r"\bcooking oil\b"]),
    ("beer", "Bia", [r"\bbia\b", r"\bbeer\b"]),
    ("milk_powder", "Sữa bột", [r"\bsua bot\b", r"\bsua ensure\b"]),
    ("fresh_milk", "Sữa tươi", [r"\bsua tuoi\b"]),
    ("whey", "Whey Protein", [r"\bwhey\b", r"\bprotein\b"]),
    ("fish_oil", "Dầu cá / Omega 3", [r"\bdau ca\b", r"\bfish oil\b", r"\bomega\b"]),
    # Accessories & Apparel
    ("phone_case", "Ốp lưng điện thoại", [r"\bop lung\b", r"\bop dien thoai\b", r"\bphone case\b"]),
    ("screen_protector", "Kính cường lực", [r"\bcuong luc\b", r"\bscreen protector\b"]),
    ("charger_cable", "Cáp / Dây sạc / Dây nguồn", [r"\bcap sac\b", r"\bday sac\b", r"\bday nguon\b", r"\bhardwire kit\b", r"\bcharging cable\b"]),
    ("charger_adapter", "Củ sạc / Bộ sạc", [r"\bcu sac\b", r"\bcoc sac\b", r"\bcharger adapter\b"]),
    ("ink_toner", "Hộp mực / Mực in", [r"\bhop muc\b", r"\bmuc in\b", r"\btoner\b", r"\bcartridge\b"]),
    ("filter_part", "Lõi lọc / Màng lọc thay thế", [r"\bloi loc\b", r"\bmang loc\b", r"\bfilter replacement\b"]),
    ("hat", "Mũ / Nón", [r"\bmu noi\b", r"\bmu luoi trai\b", r"\bberet\b", r"\bcap\b"]),
    ("jacket", "Áo khoác / Áo gió", [r"\bao khoac\b", r"\bao gio\b", r"\bcardigan\b", r"\bjacket\b", r"\bhoodie\b"]),
    ("sandals", "Dép / Xăng đan", [r"\bxang dan\b", r"\bdep\b", r"\bsandal\b"]),
    ("socks", "Tất / Vớ", [r"\bdoi tat\b", r"\btat dai\b", r"\bvo\b", r"\bsocks\b"]),
    ("bag", "Túi xách / Balo", [r"\btui deo\b", r"\btui xach\b", r"\bbalo\b", r"\bbackpack\b"]),
    ("diaper", "Bỉm / Tã trẻ em", [r"\bbim quan\b", r"\bbim dan\b", r"\bbim\b", r"\bta quan\b", r"\bta dan\b", r"\bta vai\b", r"\bdiaper\b"]),
]

# Accessory / consumable head indicators for domain-agnostic Accessory-vs-Main-Device conflict detection
ACCESSORY_HEAD_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:day nguon|hardwire kit|cap sac|day sac|cu sac|bo sac)\b", "Dây nguồn / Cáp / Sạc phụ kiện"),
    (r"\b(?:hop muc|muc in|toner|cartridge)\b", "Hộp mực / Vật tư tiêu hao"),
    (r"\b(?:loi loc|mang loc|tam loc|bo loc thay the|filter replacement)\b", "Lõi lọc / Màng lọc thay thế"),
    (r"\b(?:op lung|bao da|kinh cuong luc|mieng dan|vo bao ve|tui dung|bao dan)\b", "Ốp lưng / Bao bảo vệ / Phụ kiện"),
    (r"\b(?:pin thay the|dau ban chai|luoi dao thay the|phu kien thay the|linh kien thay the)\b", "Linh kiện / Phụ kiện thay thế"),
]
TARGET_FOR_CLAUSE_RE = re.compile(
    r"\b(?:dung cho|danh cho|thay the cho|tuong thich voi|cho may|cho camera|cho dien thoai|cho iphone|cho xiaomi|for)\b"
)

# Mutually exclusive formula, flavor, diet, switch, bean & sub-line variants (ASCII patterns)
VARIANT_GROUPS: Dict[str, List[Tuple[str, str, List[str]]]] = {
    "skincare_formula": [
        ("oily_skin", "Da dầu / Tạo bọt (Oily / Foaming)", [r"\bda dau\b", r"\boily skin\b", r"\bfoaming\b", r"\bkiem dau\b"]),
        ("dry_skin", "Da khô / Dưỡng ẩm sâu (Dry / Hydrating)", [r"\bda kho\b", r"\bdry skin\b", r"\bhydrating\b", r"\brat kho\b"]),
        ("acne_sa", "Trị mụn / Salicylic Acid (SA / BHA)", [r"\bsa smoothing\b", r"\bsalicylic\b", r"\bblemesh\b", r"\bblemish\b", r"\btri mun\b", r"\bgiam mun\b", r"\bda mun\b"]),
        ("retinol", "Retinol", [r"\bretinol\b", r"\bresurfacing\b"]),
        ("vit_c", "Vitamin C / Niacinamide", [r"\bvitamin c\b", r"\bniacinamide\b", r"\btrang da\b"]),
        ("var_healbalm", "Phiên bản Healbalm", [r"\bhealbalm\b"]),
        ("var_healssence_coral", "Phiên bản Healssence Coral", [r"\bhealssence\s+coral\b", r"\bcoral\b"]),
        ("var_healssence", "Phiên bản Healssence", [r"\bhealssence\b(?!\s+coral)"]),
        ("var_berry_pink", "Phiên bản Berry Pink", [r"\bberry\s+pink\b"]),
    ],
    "flavor": [
        ("vanilla", "Vị Vani (Vanilla)", [r"\bvani\b", r"\bvanilla\b"]),
        ("chocolate", "Vị Socola (Chocolate)", [r"\bsocola\b", r"\bchocolate\b", r"\bcacao\b"]),
        ("strawberry", "Vị Dâu (Strawberry)", [r"\bvi dau\b", r"\bhuong dau\b", r"\bstrawberry\b"]),
        ("matcha_flv", "Vị Matcha / Trà xanh", [r"\bvi matcha\b", r"\bvi tra xanh\b"]),
        ("banana", "Vị Chuối", [r"\bvi chuoi\b", r"\bbanana\b"]),
    ],
    "sugar_level": [
        ("no_sugar", "Không đường", [r"\bkhong duong\b", r"\bsugar free\b", r"\bunsweetened\b"]),
        ("low_sugar", "Ít đường", [r"\bit duong\b", r"\blow sugar\b"]),
        ("sweetened", "Có đường", [r"\bco duong\b", r"\bsweetened\b"]),
    ],
    "coffee_bean": [
        ("arabica", "Hạt Arabica", [r"\barabica\b"]),
        ("robusta", "Hạt Robusta", [r"\brobusta\b"]),
        ("culi", "Hạt Culi", [r"\bculi\b"]),
    ],
    "guitar_style": [
        ("acoustic", "Guitar Acoustic", [r"\bacoustic\b"]),
        ("classic", "Guitar Classic", [r"\bclassic\b"]),
        ("electric", "Guitar Điện (Electric)", [r"\belectric guitar\b", r"\bguitar dien\b"]),
    ],
    "kb_switch": [
        ("red_sw", "Red Switch", [r"\bred\s*switch\b"]),
        ("blue_sw", "Blue Switch", [r"\bblue\s*switch\b"]),
        ("brown_sw", "Brown Switch", [r"\bbrown\s*switch\b"]),
    ],
}

# Broad cross-domain brand registry (ASCII / diacritic-free patterns) to prevent
# cross-brand false matches within the same category (e.g., Mediheal != Carmex != Omi Menturm != Vaseline).
BRAND_PATTERNS: List[Tuple[str, str, List[str]]] = [
    # Lip care, Skincare & Cosmetics
    ("mediheal", "Mediheal", [r"\bmediheal\b", r"\bpantenolips\b", r"\blabocare\b"]),
    ("carmex", "Carmex", [r"\bcarmex\b"]),
    ("omi_menturm", "Omi Menturm", [r"\bomi\s+menturm\b", r"\bmenturm\b", r"\bomi\s+brotherhood\b"]),
    ("vaseline", "Vaseline", [r"\bvaseline\b"]),
    ("dhc", "DHC", [r"\bdhc\b"]),
    ("cocoon", "Cocoon", [r"\bcocoon\b"]),
    ("cerave", "CeraVe", [r"\bcerave\b"]),
    ("cetaphil", "Cetaphil", [r"\bcetaphil\b"]),
    ("la_roche_posay", "La Roche-Posay", [r"\bla\s*roche\s*posay\b", r"\blrp\b"]),
    ("bioderma", "Bioderma", [r"\bbioderma\b"]),
    ("loreal", "L'Oréal", [r"\bl\s*oreal\b", r"\bloreal\b"]),
    ("garnier", "Garnier", [r"\bgarnier\b"]),
    ("nivea", "Nivea", [r"\bnivea\b"]),
    ("eucerin", "Eucerin", [r"\beucerin\b"]),
    ("neutrogena", "Neutrogena", [r"\bneutrogena\b"]),
    ("innisfree", "Innisfree", [r"\binnisfree\b"]),
    ("laneige", "Laneige", [r"\blaneige\b"]),
    ("senka", "Senka", [r"\bsenka\b"]),
    ("anessa", "Anessa", [r"\banessa\b"]),
    ("sunplay", "Sunplay", [r"\bsunplay\b", r"\bskin aqua\b"]),
    ("klairs", "Klairs", [r"\bklairs\b"]),
    ("the_ordinary", "The Ordinary", [r"\bthe ordinary\b"]),
    ("some_by_mi", "Some By Mi", [r"\bsome by mi\b"]),
    ("skin1004", "Skin1004", [r"\bskin1004\b"]),
    ("cosrx", "COSRX", [r"\bcosrx\b"]),
    ("torriden", "Torriden", [r"\btorriden\b"]),
    ("hada_labo", "Hada Labo", [r"\bhada labo\b"]),
    ("simple", "Simple", [r"\bsimple\b(?=\s+(?:sua rua mat|tay trang|toner|gel|kind|micellar|cleanser))"]),
    ("paulas_choice", "Paula's Choice", [r"\bpaula'?s\s+choice\b"]),
    ("obagi", "Obagi", [r"\bobagi\b"]),
    ("black_rouge", "Black Rouge", [r"\bblack rouge\b"]),
    ("romand", "Rom&nd", [r"\bromand\b", r"\brom&nd\b"]),
    ("3ce", "3CE", [r"\b3ce\b"]),
    ("maybelline", "Maybelline", [r"\bmaybelline\b"]),
    ("dior", "Dior", [r"\bdior\b"]),
    ("ysl", "YSL", [r"\bysl\b", r"\byves saint laurent\b"]),
    ("lipice", "LipIce", [r"\blipice\b"]),
    ("rohto", "Rohto", [r"\brohto\b"]),
    ("astrid", "Astrid", [r"\bastrid\b"]),
    ("colab", "COLAB", [r"\bcolab\b"]),
    ("sudocrem", "Sudocrem", [r"\bsudocrem\b"]),
    ("dove", "Dove", [r"\bdove\b"]),
    ("head_shoulders", "Head & Shoulders", [r"\bhead\s*(?:&|and)?\s*shoulders\b"]),
    ("sunsilk", "Sunsilk", [r"\bsunsilk\b"]),
    ("pantene", "Pantene", [r"\bpantene\b"]),
    ("tresemme", "TRESemmé", [r"\btresemme\b"]),
    ("lifebuoy", "Lifebuoy", [r"\blifebuoy\b"]),
    ("ponds", "Pond's", [r"\bpond'?s\b"]),
    # Electronics, Tech & Accessories
    ("apple", "Apple", [r"\bapple\b", r"\biphone\b", r"\bmacbook\b", r"\bipad\b", r"\bairpods\b"]),
    ("samsung", "Samsung", [r"\bsamsung\b", r"\bgalaxy\b"]),
    ("xiaomi", "Xiaomi", [r"\bxiaomi\b", r"\bredmi\b", r"\bpoco\b", r"\bmijia\b"]),
    ("oppo", "OPPO", [r"\boppo\b"]),
    ("vivo", "Vivo", [r"\bvivo\b"]),
    ("realme", "Realme", [r"\brealme\b"]),
    ("sony", "Sony", [r"\bsony\b"]),
    ("lg", "LG", [r"\blg\b(?=\s+(?:tivi|tv|may|tu|dieu hoa|man hinh|oled|uhd|inverter))"]),
    ("logitech", "Logitech", [r"\blogitech\b"]),
    ("razer", "Razer", [r"\brazer\b"]),
    ("keychron", "Keychron", [r"\bkeychron\b"]),
    ("akko", "Akko", [r"\bakko\b"]),
    ("corsair", "Corsair", [r"\bcorsair\b"]),
    ("asus", "ASUS", [r"\basus\b", r"\brog\b", r"\btuf\b", r"\bvivobook\b", r"\bzenbook\b"]),
    ("acer", "Acer", [r"\bacer\b", r"\bnitro\b"]),
    ("dell", "Dell", [r"\bdell\b", r"\binspiron\b", r"\bxps\b"]),
    ("hp", "HP", [r"\bhp\b(?=\s+(?:laptop|pavilion|envy|victus|may in|laserjet|probook|elitebook))"]),
    ("lenovo", "Lenovo", [r"\blenovo\b", r"\bthinkpad\b", r"\bideapad\b", r"\blegion\b"]),
    ("msi", "MSI", [r"\bmsi\b"]),
    ("gigabyte", "Gigabyte", [r"\bgigabyte\b", r"\baorus\b"]),
    ("canon", "Canon", [r"\bcanon\b"]),
    ("epson", "Epson", [r"\bepson\b"]),
    ("brother", "Brother", [r"\bbrother\b(?=\s+(?:may in|hl|dcp|mfc|toner|muc))"]),
    ("imou", "Imou", [r"\bimou\b"]),
    ("ezviz", "Ezviz", [r"\bezviz\b"]),
    ("tp_link", "TP-Link", [r"\btp\s*link\b", r"\btapo\b"]),
    ("ugreen", "UGREEN", [r"\bugreen\b"]),
    ("baseus", "Baseus", [r"\bbaseus\b"]),
    ("anker", "Anker", [r"\banker\b"]),
    ("jbl", "JBL", [r"\bjbl\b"]),
    ("marshall", "Marshall", [r"\bmarshall\b"]),
    ("bose", "Bose", [r"\bbose\b"]),
    ("sandisk", "SanDisk", [r"\bsandisk\b"]),
    ("kingston", "Kingston", [r"\bkingston\b"]),
    ("70mai", "70mai", [r"\b70mai\b"]),
    ("vietmap", "Vietmap", [r"\bvietmap\b"]),
    ("casio", "Casio", [r"\bcasio\b"]),
    # Home & Kitchen Appliances
    ("sunhouse", "Sunhouse", [r"\bsunhouse\b"]),
    ("kangaroo", "Kangaroo", [r"\bkangaroo\b"]),
    ("philips", "Philips", [r"\bphilips\b"]),
    ("locknlock", "Lock&Lock", [r"\block\s*&?\s*lock\b", r"\blocknlock\b"]),
    ("elmich", "Elmich", [r"\belmich\b"]),
    ("bluestone", "BlueStone", [r"\bbluestone\b"]),
    ("panasonic", "Panasonic", [r"\bpanasonic\b"]),
    ("sharp", "Sharp", [r"\bsharp\b"]),
    ("toshiba", "Toshiba", [r"\btoshiba\b"]),
    ("electrolux", "Electrolux", [r"\belectrolux\b"]),
    ("midea", "Midea", [r"\bmidea\b"]),
    ("bear", "Bear", [r"\bbear\b(?=\s+(?:noi|may|bep|am|chao|lo|nuong|hap|xay))"]),
    ("deerma", "Deerma", [r"\bdeerma\b"]),
    ("roborock", "Roborock", [r"\broborock\b"]),
    ("ecovacs", "Ecovacs", [r"\becovacs\b"]),
    ("dreame", "Dreame", [r"\bdreame\b"]),
    ("dyson", "Dyson", [r"\bdyson\b"]),
    # Apparel, Sports, Auto, Music, FMCG
    ("nike", "Nike", [r"\bnike\b"]),
    ("adidas", "Adidas", [r"\badidas\b"]),
    ("puma", "Puma", [r"\bpuma\b"]),
    ("converse", "Converse", [r"\bconverse\b"]),
    ("vans", "Vans", [r"\bvans\b"]),
    ("uniqlo", "Uniqlo", [r"\buniqlo\b"]),
    ("yonex", "Yonex", [r"\byonex\b"]),
    ("lining", "Li-Ning", [r"\bli\s*ning\b", r"\blining\b"]),
    ("yamaha", "Yamaha", [r"\byamaha\b"]),
    ("motul", "Motul", [r"\bmotul\b"]),
    ("castrol", "Castrol", [r"\bcastrol\b"]),
    ("ensure", "Ensure", [r"\bensure\b"]),
    ("vinamilk", "Vinamilk", [r"\bvinamilk\b"]),
    ("optimum_nutrition", "Optimum Nutrition", [r"\boptimum nutrition\b", r"\bgold standard\b"]),
    ("trung_nguyen", "Trung Nguyên", [r"\btrung nguyen\b", r"\bg7\b"]),
    ("nescafe", "Nescafé", [r"\bnescafe\b"]),
    ("heineken", "Heineken", [r"\bheineken\b"]),
    ("tiger", "Tiger", [r"\btiger\b(?=\s+(?:bia|crystal|lon|thung))"]),
    ("huggies", "Huggies", [r"\bhuggies\b"]),
    ("pampers", "Pampers", [r"\bpampers\b"]),
    ("bobby", "Bobby", [r"\bbobby\b"]),
    ("moony", "Moony", [r"\bmoony\b"]),
    ("merries", "Merries", [r"\bmerries\b"]),
]

# Universal hardware/product edition tiers
EDITION_TIERS: List[Tuple[str, str, str]] = [
    ("pro_max", "Pro Max", r"\bpro\s+max\b"),
    ("ultra", "Ultra", r"\bultra\b"),
    ("pro", "Pro", r"\bpro\b"),
    ("plus", "Plus", r"\bplus\b"),
    ("max", "Max", r"\bmax\b"),
    ("compact", "Compact", r"\bcompact\b"),
    ("mini", "Mini", r"\bmini\b"),
    ("lite", "Lite", r"\blite\b"),
    ("air", "Air", r"\bair\b"),
    ("se", "SE", r"\bse\b"),
    ("fe", "FE", r"\bfe\b"),
    ("ti", "Ti", r"\bti\b"),
]
# Phrases where a tier keyword is part of the product name/category rather than an edition tier
_TIER_FALSE_CONTEXT = [
    (r"\bair\s+force\b", "air"),
    (r"\bair\s+purifier\b", "air"),
    (r"\bair\s+fryer\b", "air"),
    (r"\bair\s+compressor\b", "air"),
    (r"\bmacbook\s+air\b", ""),  # genuine tier!
    (r"\bipad\s+air\b", ""),
    (r"\bfreeship\s+max\b", "max"),
    (r"\bfreeship\s+xtra\b", "xtra"),
]

VARIANT_TAG_RE = re.compile(r"\[\s*phân loại\s*:\s*([^\]]+)\]", re.IGNORECASE)

# Diacritic-invariant color families (note: avoid matching "trắng đen" = monochrome printer as a color conflict)
COLOR_FAMILIES: List[Tuple[str, str, List[str]]] = [
    ("blue", "Xanh dương (Blue/Navy)", [r"\bxanh duong\b", r"\bxanh bien\b", r"\bxanh navy\b", r"\bnavy\b", r"\bblue\b"]),
    ("green", "Xanh lá / Ngọc (Green/Teal)", [r"\bxanh la\b", r"\bxanh ngoc\b", r"\bxanh reu\b", r"\bgreen\b", r"\bteal\b", r"\bmint\b"]),
    ("red", "Đỏ (Red)", [r"\bmau do\b", r"\bdo do\b", r"\bred\b(?!\s*switch)"]),
    ("black", "Đen (Black/Graphite)", [r"\bmau den\b", r"\bvo den\b", r"\bden nham\b", r"\bgraphite\b", r"\bblack\b", r"\b(?:size|co|low|light)\s+\d*\s*den\b", r"\bden\s+(?:size|co)\b"]),
    ("white", "Trắng (White)", [r"\bmau trang\b", r"\bwhite\b", r"\b(?:low|light|size|co)\s+trang\b", r"\btrang\s+(?:size|co)\b"]),
    ("pink", "Hồng (Pink)", [r"\bmau hong\b", r"\bpink\b"]),
    ("yellow", "Vàng (Yellow/Gold)", [r"\bmau vang\b", r"\byellow\b"]),
    ("purple", "Tím (Purple)", [r"\bmau tim\b", r"\bpurple\b"]),
    ("brown", "Nâu (Brown)", [r"\bmau nau\b", r"\bbrown\b(?!\s*switch)"]),
    ("silver", "Bạc / Xám (Silver/Gray)", [r"\bmau bac\b", r"\bmau xam\b", r"\bgray\b", r"\bgrey\b"]),
]

# Universal numeric spec patterns (ASCII normalized!)
SPEC_PATTERNS: List[Tuple[str, str, str, float]] = [
    ("volume_ml", "Dung tích", r"\b(\d+(?:[.,]\d+)?)\s*(ml)\b", 1.0),
    ("volume_ml", "Dung tích", r"\b(\d+(?:[.,]\d+)?)\s*(l|lit)\b", 1000.0),
    ("volume_ml", "Dung tích", r"\b(\d+(?:[.,]\d+)?)\s*(?:fl\.?\s*oz)\b", 29.5735),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(mg)\b", 0.001),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(g|gr|gam)\b", 1.0),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(kg)\b", 1000.0),
    ("weight_g", "Khối lượng", r"\b(\d+(?:[.,]\d+)?)\s*(lb|lbs)\b", 453.592),
    ("storage_gb", "Bộ nhớ / RAM", r"\b(\d+)\s*(gb)\b", 1.0),
    ("storage_gb", "Bộ nhớ / RAM", r"\b(\d+(?:[.,]\d+)?)\s*(tb)\b", 1024.0),
    ("size_mm", "Kích thước", r"\b(\d+(?:[.,]\d+)?)\s*(mm)\b", 1.0),
    ("size_mm", "Kích thước", r"\b(\d+(?:[.,]\d+)?)\s*(cm)\b", 10.0),
    ("screen_inch", "Màn hình", r"\b(\d+(?:[.,]\d+)?)\s*(inch)\b", 1.0),
    ("power_w", "Công suất", r"\b(\d+(?:[.,]\d+)?)\s*(w)\b", 1.0),
    ("power_w", "Công suất", r"\b(\d+(?:[.,]\d+)?)\s*(kw)\b", 1000.0),
    ("pack_count", "Số lượng / Quy cách", r"\b(?:thung|loc|hop|lo|set|combo|goi|pack|tui)?\s*(\d{1,4})\s*(lon|vien|mieng|cai|cuon|doi|pack|pcs|ct)\b", 1.0),
]

SHOE_SIZE_RE = re.compile(r"\b(?:size|co|sz)\s*[:\-]?\s*(\d{2}(?:\.5)?)\b")
APPAREL_SIZE_RE = re.compile(r"\b(?:size|co|sz)\s*[:\-]?\s*(xxs|xs|s|m|l|xl|xxl|2xl|3xl)\b")

# Universal alphanumeric model code patterns
# Matches: SHD6011, RTX 4060, LBP 2900, FX-580VN X, WH-1000XM5, A500S, M139, K2, K8, F310, C40, HD9252/90, STH3010/70, X1504ZA
_MODEL_COMPLEX_RE = re.compile(
    r"\b([a-z]{1,6})[- ]?(\d{2,5}[a-z0-9]{0,5})(?:/\d{1,3})?\b"
)
_SHORT_MODEL_RE = re.compile(r"\b([a-z])(\d{1,2}[a-z]?)\b")
_WORD_NUM_MODEL_RE = re.compile(r"\b(astrox|iphone|galaxy|pixel|watch|series|redmi note|motul|purifier|keychron)\s+([a-z]?\d{1,4}[a-z]{0,2})\b")

IGNORE_CODE_PREFIXES = {
    "ml", "kg", "cm", "mm", "gb", "tb", "hz", "mah", "spf", "pa", "uv", "hd", "ip",
    "v", "k", "x", "w", "l", "g", "mg", "lb", "lbs", "oz", "gr", "gam", "lit", "kw",
    "thang", "ngay", "don", "loai", "size", "co", "set", "hop", "goi", "lon", "vien",
    "thung", "loc", "chai", "tui", "bo", "gen", "ddr", "gddr", "pcie", "usb", "bt",
    "bh", "nam", "gio", "phut", "ms", "fps", "dpi", "rpm", "btu", "va", "db", "inch",
    "wifi", "os", "win", "ram", "rom", "ssd", "hdd", "cpu", "gpu", "led", "lcd",
}
IGNORE_EXACT_CODES = {
    "4G", "5G", "3G", "2K", "4K", "8K", "3D", "2D", "4T", "2T", "4U", "3U", "G5", "G4",
    "M2", "10W40", "5W30", "10W30", "2280", "100", "24H", "12V", "24V", "220V", "30H",
    "12A", "UP02", "V1", "V2", "V3",
}

# Common Vietnamese & e-commerce generic/descriptor/origin words that are NEVER standalone unknown brand names
_NON_BRAND_WORDS: Set[str] = {
    # Vietnamese product / descriptor / promo vocabulary
    "san", "pham", "chinh", "hang", "moi", "nhat", "cao", "cap", "gia", "re", "soc", "sieu",
    "tot", "dep", "ben", "nhe", "nho", "lon", "dai", "ngan", "day", "mong", "cung", "mem",
    "sac", "net", "muot", "thom", "mat", "nong", "lanh", "am", "kho", "dau", "mun", "trang",
    "den", "xanh", "do", "vang", "hong", "tim", "nau", "bac", "xam", "kem", "sua", "nuoc",
    "gel", "bot", "tinh", "chat", "dau", "son", "duong", "rua", "tay", "tam", "goi", "xa",
    "chong", "nang", "tham", "nhon", "diu", "nhe", "sach", "sau", "cap", "am", "phuc", "hoi",
    "may", "tinh", "xach", "ban", "phim", "chuot", "tai", "nghe", "loa", "dien", "thoai",
    "dong", "ho", "thong", "minh", "khong", "day", "co", "hoc", "co", "khi", "noi", "chien",
    "chao", "bep", "loc", "khi", "hut", "bui", "lau", "nha", "ui", "la", "hoi", "xay", "ep",
    "giay", "dep", "ao", "quan", "mu", "non", "tui", "balo", "vo", "tat", "vot", "cau", "long",
    "dan", "ca", "phe", "tra", "bia", "thung", "loc", "hop", "chai", "tuyp", "hu", "binh",
    "goi", "vien", "mieng", "chiec", "cai", "doi", "cuon", "combo", "set", "bo", "cap", "qua",
    "tang", "kem", "cho", "dung", "danh", "thay", "the", "phu", "kien", "linh", "op", "lung",
    "kinh", "cuong", "luc", "bao", "da", "day", "nguon", "muc", "in", "loi", "mang", "cam",
    "hanh", "trinh", "o", "to", "xe", "nhot", "bom", "lop", "nguyen", "seal", "fullbox",
    "nhap", "khau", "noi", "dia", "quoc", "te", "viet", "nam", "nhat", "han", "trung", "my",
    "duc", "phap", "anh", "uc", "thai", "lan", "dai", "loan", "da", "lat", "buon", "thuot",
    "dat", "ha", "hcm", "tphcm", "sai", "gon", "freeship", "voucher", "flash", "sale", "mall",
    "auth", "xtra", "hoa", "toc", "giao", "nhanh", "uy", "tin", "cam", "ket", "hoan", "xu",
    "phien", "ban", "loai", "mau", "size", "co", "kich", "thuoc", "cong", "suat", "dung", "tich",
    "khoi", "luong", "trong", "luong", "huong", "vi", "khong", "duong", "it", "tuoi", "tiet",
    "trung", "rang", "moc", "hat", "uong", "thuc", "bo", "sung", "sinh", "hoc", "van", "phong",
    "don", "giay", "ngu", "mat", "na", "moi", "toc", "toan", "than", "nam", "nu", "tre", "em",
    "be", "nguoi", "gia", "dinh", "chuyen", "dung", "da", "nang", "gap", "gon", "mini", "to",
    "nho", "xinh", "chuan", "tem", "phieu", "hanh", "thang", "ngay", "gio", "de", "su", "chup",
    "nhet", "chong", "on", "xuyen", "am", "tu", "tinh", "mach", "xuoi", "nguoc", "nhom", "nhua",
    "inox", "thep", "go", "tu", "nhien", "vai", "cotton", "da", "pu", "silicone", "silicon",
    "trong", "suot", "nham", "bong", "li", "mo", "kem", "thoi", "nuoc", "sap", "ban", "chay",
    "nhieu", "phan", "chiet", "tach", "le", "si", "kho", "xa", "deal", "hot", "top", "best",
    # Common English product/spec/tier descriptors (NOT brands!)
    "laptop", "notebook", "gaming", "office", "wireless", "bluetooth", "mechanical", "keyboard",
    "mouse", "headphone", "headset", "earbuds", "earphone", "speaker", "camera", "dashcam",
    "printer", "laser", "scanner", "monitor", "screen", "display", "tablet", "phone", "smartphone",
    "watch", "smartwatch", "charger", "adapter", "cable", "case", "cover", "protector", "glass",
    "filter", "cartridge", "toner", "serum", "cream", "lotion", "cleanser", "foaming", "hydrating",
    "moisturizing", "moisturizer", "sunscreen", "sunblock", "shampoo", "conditioner", "wash",
    "scrub", "mask", "balm", "lipstick", "tint", "perfume", "oil", "water", "micellar", "acid",
    "vitamin", "retinol", "niacinamide", "salicylic", "hyaluronic", "collagen", "peptide", "zinc",
    "milk", "protein", "whey", "coffee", "matcha", "tea", "beer", "fish", "omega", "vitamin",
    "shoe", "shoes", "sneaker", "sneakers", "running", "sport", "sports", "jacket", "hoodie",
    "shirt", "pants", "hat", "cap", "helmet", "sandal", "socks", "bag", "backpack", "guitar",
    "acoustic", "classic", "electric", "badminton", "racket", "vacuum", "robot", "purifier",
    "fryer", "iron", "steam", "blender", "stove", "pan", "pot", "motor", "compressor", "pump",
    "pro", "max", "ultra", "plus", "lite", "air", "mini", "compact", "slim", "light", "heavy",
    "super", "hyper", "mega", "turbo", "smart", "auto", "manual", "digital", "analog", "dual",
    "triple", "quad", "single", "double", "multi", "universal", "original", "genuine", "official",
    "authentic", "premium", "luxury", "deluxe", "classic", "modern", "basic", "standard", "special",
    "limited", "edition", "series", "version", "model", "type", "style", "design", "color",
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple", "brown", "gray", "grey",
    "silver", "gold", "rose", "coral", "mint", "navy", "beige", "cream", "clear", "transparent",
    "matte", "glossy", "soft", "hard", "smooth", "fresh", "pure", "natural", "organic", "gentle",
    "daily", "night", "day", "deep", "rich", "extra", "strong", "fast", "quick", "easy", "safe",
    "clean", "dry", "oily", "sensitive", "acne", "care", "skin", "face", "body", "hair", "lip",
    "lips", "hand", "foot", "eye", "eyes", "baby", "kids", "men", "women", "unisex", "adult",
    "home", "kitchen", "travel", "outdoor", "indoor", "portable", "foldable", "rechargeable",
    "waterproof", "dustproof", "shockproof", "anti", "free", "zero", "sugar", "low", "high",
    "full", "half", "long", "short", "wide", "narrow", "big", "small", "medium", "large",
    "hotswap", "switch", "rgb", "led", "lcd", "oled", "ips", "fhd", "qhd", "uhd", "nvme", "pcie",
    "ssd", "hdd", "ram", "rom", "cpu", "gpu", "vga", "core", "geforce", "radeon", "gddr", "ddr",
    "wifi", "gps", "nfc", "anc", "enc", "tws", "usb", "hdmi", "vna", "ssvn", "global", "intl",
    "odourless", "odorless", "unscented", "fragrance", "scent", "flavor", "vanilla", "chocolate",
    "strawberry", "banana", "arabica", "robusta", "culi", "uji", "pocketable", "protection",
    "smoothing", "blemish", "resurfacing", "micellar", "hardwire", "kit", "replacement", "pack",
    "box", "bottle", "tube", "jar", "can", "tin", "pouch", "bag", "roll", "sheet", "pad", "pads",
    "moussant", "sebiaclear", "portulaca", "beeswax", "hybrid", "camshield", "momentum",
    "reaper", "aluminum", "monochrome", "bitex", "qmk", "via",
}

# Short Vietnamese modifier tokens that may appear between product type and brand name
_POST_TYPE_MODIFIERS: Set[str] = {
    "co", "khong", "day", "bluetooth", "chup", "tai", "nhet", "chong", "on", "nuoc", "nang",
    "tao", "bot", "diu", "nhe", "duong", "am", "tri", "mun", "trang", "den", "laser", "mau",
    "mini", "cam", "tay", "hoi", "the", "thao", "chay", "bo", "gio", "hat", "rang", "moc",
    "tiet", "trung", "tuoi", "bot", "uong", "hanh", "trinh", "o", "to", "xe", "may", "kinh",
    "am", "trong", "suot", "silicone", "da", "mem", "cung", "thay", "the", "van", "phong",
    "khoa", "hoc", "sinh", "gaming", "thong", "minh", "tu", "dong", "lau", "nha", "gap", "gon",
    "3", "4", "5", "4g", "5g", "2", "1", "fullface", "sieu", "cao", "cap", "moi", "chinh", "hang",
    "nhap", "khau", "noi", "dia", "nhat", "han", "my", "phap", "duc", "uc", "anh", "thai",
}

_FOREIGN_BRAND_CUE_RE = re.compile(
    r"(?:[fjwz]|(?:bl|br|cl|cr|dr|fl|fr|gl|gr|kl|kr|pl|pr|sc|sh|sk|sl|sm|sn|sp|sq|st|sv|sw|ck|ph|th|gh|rh|vr|rx|xs|zz|ll|ss|tt|pp|nn|mm|ee|oo|ae|eu|ou|au|ey|oy|ix|ex|ax|ox|yx))"
)

# Multi-pack / Combo / Bundle quantity patterns (ASCII normalized, applied after stripping free-gift tails)
# Note: requires container noun for "cap" so Vietnamese "học sinh cấp 3" / "cấp 2" is NEVER confused with "cặp 2 chai"!
_COMBO_PREFIX_RE = re.compile(
    r"\b(?:combo|set|loc|thung|(?<!chay )(?<!dong )bo)\s+(\d{1,2})\b(?:\s+(?:chai|tuyp|lo|hop|tui|goi|lon|hu|binh|cay|thoi|chiec|cai|doi|cuon|mieng))?(?!\s*(?:ml|l|lit|g|gr|gam|kg|mg|gb|tb|mm|cm|w|kw|inch|v|hz|mah|pa|k|h|%))"
)
_CAP_PAIR_RE = re.compile(
    r"\bcap\s+(\d{1,2})\s+(?:chai|tuyp|lo|hop|tui|goi|lon|hu|binh|cay|thoi|chiec|cai|doi|cuon|mieng)\b"
)
_UNIT_MULTI_RE = re.compile(
    r"(?<!\d[.,])\b(\d{1,2})\s+(chai|tuyp|lo|hop|tui|goi|hu|binh|cay|thoi)\b(?!\s*(?:ml|l|lit|g|gr|gam|kg|mg|vien|mieng))"
)
_MULT_X_SPEC_RE = re.compile(
    r"\b(\d{1,2})\s*x\s*\d+(?:[.,]\d+)?\s*(?:ml|l|lit|g|gr|gam|kg|vien|mieng)\b"
)
_STANDALONE_X_QTY_RE = re.compile(
    r"(?:^|\s)x\s*(\d{1,2})\b(?!\s*(?:ml|l|lit|g|gr|gam|kg|mm|cm|inch|w|gb|tb))"
)


def _norm_edit_dist(a: str, b: str) -> float:
    """Normalized Levenshtein edit distance in [0, 1] to prevent typo false-conflicts on zero-shot brands."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / float(max(la, lb))


def _is_plausible_zeroshot_brand(tok_ascii: str, raw_tokens_case: Dict[str, str], from_brand_slot: bool = False) -> bool:
    """Determine if a clean token looks like a genuine proper-noun / unseen brand entity rather than generic text."""
    t = tok_ascii.strip().lower()
    if len(t) < 2 or len(t) > 18:
        return False
    if t in _NON_BRAND_WORDS or t in IGNORE_CODE_PREFIXES:
        return False
    # Exclude pure numbers or model codes with digits (model codes are handled separately by model verifier)
    if any(ch.isdigit() for ch in t):
        return False
    if not t.isalpha():
        return False
    orig = raw_tokens_case.get(t, t)
    is_all_caps = len(orig) >= 2 and orig.isupper() and len(orig) <= 5
    is_camel = any(c.isupper() for c in orig[1:]) and any(c.islower() for c in orig)
    is_title = len(orig) >= 3 and orig[0].isupper() and orig[1:].islower()
    has_foreign_cue = bool(_FOREIGN_BRAND_CUE_RE.search(t))

    if is_all_caps and len(t) >= 2:
        return True
    if is_camel and len(t) >= 4:
        return True
    if from_brand_slot:
        # In the exact brand slot right after product type (e.g., "Sữa rửa mặt SVR", "Son dưỡng Blistex", "Bàn phím cơ Aula")
        if len(t) >= 3 and (has_foreign_cue or is_title or len(t) >= 4):
            return True
        return False
    # Outside explicit brand slot (leading position), require stronger orthographic brand evidence
    if len(t) >= 4 and (has_foreign_cue and (is_title or orig == t)):
        return True
    return False


def _extract_zeroshot_brand_candidates(
    raw_clause: str,
    ascii_clause: str,
    type_end_positions: List[int],
) -> List[str]:
    """Extract plausible unseen brand tokens structurally (post-product-type slot & leading proper entity)."""
    # Build lowercase-ascii -> original-cased surface lookup from raw clause
    raw_no_brackets = re.sub(r"\[[^\]]*\]", " ", raw_clause or "")
    raw_tokens_case: Dict[str, str] = {}
    for w in re.findall(r"[A-Za-z\u00C0-\u1EF9][A-Za-z0-9\u00C0-\u1EF9'&\-]*", raw_no_brackets):
        w_clean = re.sub(r"[^a-z0-9]", "", strip_vn_diacritics(w).lower())
        if w_clean and w_clean not in raw_tokens_case:
            raw_tokens_case[w_clean] = re.sub(r"[^A-Za-z0-9]", "", strip_vn_diacritics(w))

    cands: List[str] = []

    # Slot 1: Immediately after detected product-type phrase (skipping up to 3 short Vietnamese modifiers)
    for end_pos in type_end_positions[:2]:
        tail = ascii_clause[end_pos:].strip()
        tail_toks = re.findall(r"[a-z0-9]+", tail)[:6]
        skipped = 0
        for tok in tail_toks:
            if tok in _POST_TYPE_MODIFIERS and skipped < 3:
                skipped += 1
                continue
            if _is_plausible_zeroshot_brand(tok, raw_tokens_case, from_brand_slot=True):
                if tok not in cands:
                    cands.append(tok)
            break

    # Slot 2: Leading token in title (when title begins with brand name, e.g. "Blistex Medex Lip Balm")
    lead_toks = re.findall(r"[a-z0-9]+", ascii_clause)[:2]
    if lead_toks:
        t0 = lead_toks[0]
        if _is_plausible_zeroshot_brand(t0, raw_tokens_case, from_brand_slot=False):
            if t0 not in cands:
                cands.append(t0)

    return cands[:2]


def _extract_bundle_qty(s_no_gift: str) -> Optional[int]:
    """Detect explicit multi-pack / combo / bundle quantities (>=2) without confusing volume/weight specs."""
    # Remove promo phrases like "mua 2 tang 1" or "giam 20%"
    s = re.sub(r"\bmua\s+\d+\s+tang\s+\d+\b", " ", s_no_gift)
    qtys: List[int] = []
    for pat in (_COMBO_PREFIX_RE, _CAP_PAIR_RE, _UNIT_MULTI_RE, _MULT_X_SPEC_RE, _STANDALONE_X_QTY_RE):
        for m in pat.finditer(s):
            try:
                q = int(m.group(1))
                if 2 <= q <= 50:
                    qtys.append(q)
            except (ValueError, IndexError):
                continue
    if not qtys:
        return None
    return max(qtys)


def _clean_promo_for_attr(ascii_s: str) -> str:
    # Remove promo brackets except [Phan loai: ...] and [OCR: ...]
    s = re.sub(r"\[(?!phan loai:|ocr:)[^\]]*\]", " ", ascii_s)
    s = re.sub(r"\b(?:bao hanh|bh)\s+\d+\s*(?:thang|nam)\b", " ", s)
    s = re.sub(r"\b(?:tra gop|giam gia|chinh hang|auth)\s*\d+\s*%?\b", " ", s)
    s = re.sub(r"\b\d{1,3}\s*%\b", " ", s)
    s = re.sub(r"\b(?:trang den)\b", " monochrome ", s)  # Avoid treating "máy in trắng đen" as color white/black!
    return re.sub(r"\s+", " ", s).strip()


def extract_text_attributes(
    title: str,
    ocr_text: str = "",
    learned_brands: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Extract domain-agnostic structured attributes from product title (+ optional OCR text & learned brands)."""
    combined_raw = " ".join(x for x in [(title or "").strip(), (ocr_text or "").strip()] if x)
    s_raw = _norm(combined_raw)
    s_ascii_orig = _norm_ascii(combined_raw)
    if not s_ascii_orig or len(s_ascii_orig) < 3:
        return {
            "empty": True,
            "brands": [],
            "brand_labels": {},
            "zeroshot_brands": [],
            "types": [],
            "type_labels": {},
            "variants": [],
            "variant_labels": {},
            "variant_groups": {},
            "variant_tag": "",
            "tiers": [],
            "colors": [],
            "color_labels": {},
            "specs": {},
            "bundle_qty": None,
            "sizes": {},
            "models": {},
            "all_models": [],
            "accessory_head": "",
            "has_for_clause": False,
            "clean_ascii": "",
        }

    s = _clean_promo_for_attr(s_ascii_orig)
    s_nodash = re.sub(r"[-/]+", " ", s)
    s_nodash = re.sub(r"\s+", " ", s_nodash).strip()

    # 1. Accessory / Replacement-Part Head Detection FIRST (so accessory brands don't leak from "dùng cho iPhone"!)
    # Strip trailing free-gift clauses ("tặng bao đàn", "tặng kèm ốp lưng", "tặng dây sạc") so gifts never flip main product -> accessory!
    s_no_gift = re.sub(r"\b(?:tang kem|tang|kem theo|qua tang)\b.*$", " ", s_nodash).strip()
    for_match = TARGET_FOR_CLAUSE_RE.search(s_no_gift)
    head_clause = s_no_gift[: for_match.start()].strip() if for_match else s_no_gift
    # Restrict head search to leading 60% of title when no explicit "dùng cho/cho" clause is present
    if not for_match:
        h_words = head_clause.split()
        head_check = " ".join(h_words[: max(4, int(len(h_words) * 0.60))])
    else:
        head_check = head_clause
    accessory_head = ""
    for pat, lbl in ACCESSORY_HEAD_PATTERNS:
        if re.search(pat, head_check):
            accessory_head = lbl
            break

    # Scope brand & primary-type extraction to head_clause when an accessory specifies a target device ("Ốp lưng Spigen cho iPhone 15")
    brand_search_text = head_clause if (for_match and len(head_clause) >= 4 and accessory_head) else s_no_gift

    # 0. Tier-1 Brand Extraction (Known Registry + Dynamic Learned Brands from LiveDataLake)
    brands: List[str] = []
    brand_labels: Dict[str, str] = {}
    for bkey, blbl, bpats in BRAND_PATTERNS:
        if any(re.search(p, brand_search_text) for p in bpats):
            brands.append(bkey)
            brand_labels[bkey] = blbl
    if learned_brands:
        for lb in sorted(learned_brands):
            lb_norm = re.sub(r"[^a-z0-9]+", "", strip_vn_diacritics(lb).lower())
            if len(lb_norm) >= 3 and lb_norm not in brand_labels and lb_norm not in _NON_BRAND_WORDS:
                if re.search(rf"\b{re.escape(lb_norm)}\b", brand_search_text):
                    brands.append(f"learned_{lb_norm}")
                    brand_labels[f"learned_{lb_norm}"] = lb.strip().title()

    # 2. Primary Product Types (prefer head_clause if a "for/dùng cho" clause exists so "Hộp mực cho máy in" isn't typed as "Máy in"!)
    type_search_text = brand_search_text
    types: List[str] = []
    type_labels: Dict[str, str] = {}
    type_end_positions: List[int] = []
    for key, label, pats in PRODUCT_TYPES:
        earliest_m = None
        for p in pats:
            m_t = re.search(p, type_search_text)
            if m_t and (earliest_m is None or m_t.start() < earliest_m.start()):
                earliest_m = m_t
        if earliest_m is not None:
            types.append(key)
            type_labels[key] = label
            type_end_positions.append(earliest_m.end())

    # Tier-2 Zero-Shot Contextual Brand Candidates (generalizes to unseen/niche brands outside static registry!)
    raw_brand_clause = combined_raw
    if for_match and accessory_head:
        raw_for = re.search(r"\b(?:dùng cho|dung cho|dành cho|danh cho|thay thế cho|thay the cho|tương thích|cho máy|cho iphone|cho điện thoại|cho xiaomi|for)\b", raw_brand_clause, flags=re.IGNORECASE)
        if raw_for and raw_for.start() >= 4:
            raw_brand_clause = raw_brand_clause[: raw_for.start()]
    zeroshot_brands = _extract_zeroshot_brand_candidates(raw_brand_clause, brand_search_text, type_end_positions)

    # Refine hierarchical subtypes so specific subtype doesn't overlap generic parent
    if ("lip_scrub" in types or "sleeping_mask" in types) and "lip_balm" in types:
        types = [t for t in types if t != "lip_balm"]
        type_labels.pop("lip_balm", None)
    if "sleeping_mask" in types and "sheet_mask" in types:
        types = [t for t in types if t != "sheet_mask"]
        type_labels.pop("sheet_mask", None)
    if "dashcam" in types and "camera" in types:
        types = [t for t in types if t != "camera"]
        type_labels.pop("camera", None)
    if "robot_vacuum" in types and "vacuum" in types:
        types = [t for t in types if t != "vacuum"]
        type_labels.pop("vacuum", None)
    if "helmet" in types and "hat" in types:
        types = [t for t in types if t != "hat"]
        type_labels.pop("hat", None)
    if "air_fryer" in types and "pot" in types:
        types = [t for t in types if t != "pot"]
        type_labels.pop("pot", None)
    if "ink_toner" in types and "printer" in types:
        types = [t for t in types if t != "printer"]
        type_labels.pop("printer", None)
    if "filter_part" in types and "air_purifier" in types:
        types = [t for t in types if t != "air_purifier"]
        type_labels.pop("air_purifier", None)
    if "charger_cable" in types and ("camera" in types or "dashcam" in types or "smartphone" in types):
        for main_t in ("camera", "dashcam", "smartphone"):
            if main_t in types:
                types = [t for t in types if t != main_t]
                type_labels.pop(main_t, None)

    # 3. Variant Groups (skincare, flavors, sugar, coffee bean, guitar style, keyboard switch)
    variants: List[str] = []
    variant_labels: Dict[str, str] = {}
    variant_groups: Dict[str, List[str]] = {}
    for gname, gitems in VARIANT_GROUPS.items():
        for key, label, pats in gitems:
            if any(re.search(p, s_nodash) for p in pats):
                variants.append(key)
                variant_labels[key] = label
                variant_groups.setdefault(gname, []).append(key)

    # 4. Product Edition Tiers (filtering out false-context phrases like "Air Force", "Air Purifier")
    s_tier = s_nodash
    for fpat, skip_kw in _TIER_FALSE_CONTEXT:
        if skip_kw and re.search(fpat, s_tier):
            s_tier = re.sub(fpat, " ", s_tier)
    tiers: List[str] = []
    if re.search(r"\bpro\s+max\b", s_tier):
        tiers.append("pro_max")
        s_tier = re.sub(r"\bpro\s+max\b", " ", s_tier)
    for key, _, pat in EDITION_TIERS:
        if key == "pro_max":
            continue
        if re.search(pat, s_tier):
            tiers.append(key)

    # 5. Colors (diacritic-invariant)
    colors: List[str] = []
    color_labels: Dict[str, str] = {}
    for key, label, pats in COLOR_FAMILIES:
        if any(re.search(p, s_nodash) for p in pats):
            colors.append(key)
            color_labels[key] = label

    # 6. Numeric Specs (with exact unit normalization)
    specs: Dict[str, Tuple[str, Set[float]]] = {}
    for spec_key, spec_label, pat, mult in SPEC_PATTERNS:
        vals: Set[float] = set()
        for m in re.finditer(pat, s_nodash):
            try:
                v = float(m.group(1).replace(",", ".")) * mult
                if v > 0:
                    # Skip pack_count=1 if it's just "1 cái / 1 lon" unless explicit multi-pack
                    if spec_key == "pack_count" and v <= 1.0:
                        continue
                    vals.add(round(v, 3))
            except ValueError:
                continue
        if vals:
            if spec_key in specs:
                specs[spec_key][1].update(vals)
            else:
                specs[spec_key] = (spec_label, vals)

    # 7. Shoe & Apparel Sizes
    sizes: Dict[str, Set[str]] = {}
    for m in SHOE_SIZE_RE.finditer(s_nodash):
        v = float(m.group(1))
        if 15.0 <= v <= 52.0:
            sizes.setdefault("size_shoe", set()).add(m.group(1))
    for m in APPAREL_SIZE_RE.finditer(s_nodash):
        sizes.setdefault("size_apparel", set()).add(m.group(1).upper())

    # 8. Universal Alphanumeric Model Codes (collapse split codes, strip slash region suffix like /90)
    models: Dict[str, Set[str]] = {}
    # Special compound models like WH-1000XM5 or FX-580VN X
    s_model = re.sub(r"\b([a-z]{1,4})-(\d{2,5}[a-z0-9]{0,5})\s+([a-z])\b", r"\1\2\3", s)
    s_model = re.sub(r"\b([a-z]{1,4})-(\d{2,5}[a-z0-9]{0,5})\b", r"\1\2", s_model)
    # Remove numeric specs (e.g., 473ml, 16gb, 1000w, 10w40) so they don't pollute model codes
    s_model_clean = re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:ml|lit|l|mg|gr|gam|g|kg|lb|lbs|oz|gb|tb|mm|cm|inch|kw|w|mah|hz|v|pa)\b", " ", s_model)
    s_model_clean = re.sub(r"\b\d+w[-]?\d+\b", " ", s_model_clean)

    for m in _MODEL_COMPLEX_RE.finditer(s_model_clean):
        pref, num = m.group(1), m.group(2)
        code = f"{pref.upper()}{num.upper()}"
        if pref in IGNORE_CODE_PREFIXES or code in IGNORE_EXACT_CODES:
            continue
        if len(pref + num) < 3:
            continue
        # Normalize leading series codes like FX580VNX vs FX580VN -> keep canonical
        models.setdefault(pref, set()).add(code)

    # Short distinct model codes after brand/family words (e.g. "Keychron K2" vs "K8", "Astrox 77" vs "88D")
    for m in _WORD_NUM_MODEL_RE.finditer(s_model_clean):
        fam, num = m.group(1).replace(" ", "_"), m.group(2).upper()
        if num in IGNORE_EXACT_CODES:
            continue
        models.setdefault(fam, set()).add(f"{fam.upper()}_{num}")

    # Short 1-letter + 1-2 digit codes like K2, K8, S9, S24, M2 (skipping 4U/G5/5G/4G/2K/4K/4T)
    for m in _SHORT_MODEL_RE.finditer(s_model_clean):
        pref, num = m.group(1), m.group(2)
        code = f"{pref.upper()}{num.upper()}"
        if pref in IGNORE_CODE_PREFIXES or code in IGNORE_EXACT_CODES:
            continue
        # Only keep if preceded by a brand/model word (avoid stray "s 9" etc. except explicit joined token)
        if re.search(rf"\b{re.escape(pref + num)}\b", s_model_clean):
            models.setdefault(pref, set()).add(code)

    all_models = sorted({c for vs in models.values() for c in vs})

    var_tag_m = VARIANT_TAG_RE.search(title or "")
    variant_tag = _norm(var_tag_m.group(1)) if var_tag_m else ""
    bundle_qty = _extract_bundle_qty(s_no_gift)

    return {
        "empty": False,
        "brands": brands,
        "brand_labels": brand_labels,
        "zeroshot_brands": zeroshot_brands,
        "types": types,
        "type_labels": type_labels,
        "variants": variants,
        "variant_labels": variant_labels,
        "variant_groups": variant_groups,
        "variant_tag": variant_tag,
        "tiers": sorted(set(tiers)),
        "colors": colors,
        "color_labels": color_labels,
        "specs": {k: (lbl, sorted(vs)) for k, (lbl, vs) in specs.items()},
        "bundle_qty": bundle_qty,
        "sizes": {k: sorted(vs) for k, vs in sizes.items()},
        "models": {k: sorted(vs) for k, vs in models.items()},
        "all_models": all_models,
        "accessory_head": accessory_head,
        "has_for_clause": bool(for_match),
        "word_count": len(s_nodash.split()),
        "clean_ascii": brand_search_text,
    }


def extract_packaging_color_bands(img: Optional[Image.Image]) -> Dict[str, float]:
    """Measure key chromatic color-band ratios inside the central product region (excluding outer banners)."""
    if img is None:
        return {}
    im = img.convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.12), int(h * 0.16), max(1, int(w * 0.88)), max(1, int(h * 0.88))))
    crop = crop.resize((128, 128), Image.Resampling.BILINEAR)
    hsv = np.asarray(crop.convert("HSV"), dtype=np.float32)
    H = hsv[:, :, 0] * (360.0 / 255.0)
    S = hsv[:, :, 1] / 255.0
    V = hsv[:, :, 2] / 255.0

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
    """Resolve whether a multi-option listing contains a sub-variant matching a single-SKU listing."""
    if not variants_parent:
        return None
    a_single = extract_text_attributes(title_single)
    if a_single["empty"]:
        return None
    single_types = set(a_single["types"])
    single_vars = set(a_single["variants"])
    single_norm = _norm_ascii(title_single)

    best_var: Optional[str] = None
    best_score = 0
    for v in variants_parent:
        v_clean = str(v or "").strip()
        if not v_clean:
            continue
        av = extract_text_attributes(f"{title_parent} [Phân loại: {v_clean}]")
        v_types = set(av["types"])
        v_vars = set(av["variants"])
        v_norm = _norm_ascii(v_clean)

        score = 0
        if single_types and (single_types & v_types):
            score += 4
        if single_vars and (single_vars & v_vars):
            score += 3
        v_tokens = [w for w in v_norm.split() if len(w) >= 3 and w not in {"moi", "bao", "bi", "cu", "ban", "loai"}]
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


def _specs_conflict(vals_a: List[float], vals_b: List[float], tol: float = 0.10) -> bool:
    """Compare numeric spec sets cleanly, including multi-value specs like RAM+SSD (16GB+512GB vs 8GB+512GB)."""
    if not vals_a or not vals_b:
        return False

    def _close(x: float, y: float) -> bool:
        return abs(x - y) / max(x, y, 1e-6) <= tol

    # When both sides specify multiple distinct values of the same unit (e.g., RAM + Storage: [8, 512] vs [16, 512]),
    # EVERY value in the smaller set must find a close match in the larger set!
    if len(vals_a) >= 2 and len(vals_b) >= 2:
        shorter, longer = (vals_a, vals_b) if len(vals_a) <= len(vals_b) else (vals_b, vals_a)
        for v in shorter:
            if not any(_close(v, u) for u in longer):
                return True
        return False

    # Single value vs single/multi value: conflict if NO value overlaps within tolerance
    return not any(_close(va, vb) for va in vals_a for vb in vals_b)


def _model_sets_overlap(ma: Set[str], mb: Set[str]) -> bool:
    if ma & mb:
        return True
    # Allow prefix/substring match for slight seller suffix differences (e.g., FX580VN vs FX580VNX, HD9252 vs HD925290)
    # ONLY if numeric portion is identical!
    def _digits(code: str) -> str:
        return "".join(re.findall(r"\d+", code))

    for a in ma:
        da = _digits(a)
        for b in mb:
            db = _digits(b)
            if da and da == db and (a.startswith(b) or b.startswith(a)):
                return True
    return False


def verify_sku_consistency(
    title_a: str,
    title_b: str,
    img_a: Optional[Image.Image] = None,
    img_b: Optional[Image.Image] = None,
    cos_txt: Optional[float] = None,
    variants_a: Optional[List[str]] = None,
    variants_b: Optional[List[str]] = None,
    ocr_a: str = "",
    ocr_b: str = "",
    learned_brands: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Domain-agnostic fine-grained SKU consistency & conflict verifier (with OCR + Zero-Shot Brand + Combo reasoning)."""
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

    aa = extract_text_attributes(eff_title_a, ocr_text=ocr_a, learned_brands=learned_brands)
    ab = extract_text_attributes(eff_title_b, ocr_text=ocr_b, learned_brands=learned_brands)

    conflicts: List[Dict[str, str]] = []
    matches: List[str] = []
    penalty = 0.0
    if matched_variant:
        matches.append(f"Khớp phân loại con (phía {matched_variant['side']}): {matched_variant['variant']}")

    if not aa["empty"] and not ab["empty"]:
        # -1. Brand Contradiction (Tier-1 Registry/Learned + Tier-2 Zero-Shot Open-Vocabulary Brand Reasoning!)
        set_ba, set_bb = set(aa.get("brands", [])), set(ab.get("brands", []))
        brand_conflict_found = False
        if set_ba and set_bb and not (set_ba & set_bb):
            lbl_a = " / ".join(aa["brand_labels"][k] for k in aa["brands"][:2])
            lbl_b = " / ".join(ab["brand_labels"][k] for k in ab["brands"][:2])
            conflicts.append({
                "code": "brand_mismatch",
                "severity": "high",
                "title": "Khác thương hiệu / hãng sản xuất",
                "detail": f"A: {lbl_a} ≠ B: {lbl_b}",
            })
            penalty = max(penalty, 0.90)
            brand_conflict_found = True
        elif set_ba and set_bb and (set_ba & set_bb):
            bk = next(iter(set_ba & set_bb))
            matches.append(f"Cùng thương hiệu: {aa['brand_labels'][bk]}")
        else:
            # Tier-2 Zero-Shot Open-Vocabulary Brand Check (catches unseen brands like SVR vs Isis Pharma,
            # Klairs vs Caryophy, Blistex vs Burt's Bees, Spigen vs Nillkin without hardcoding!)
            z_a = aa.get("zeroshot_brands", [])
            z_b = ab.get("zeroshot_brands", [])
            txt_a = aa.get("clean_ascii", "")
            txt_b = ab.get("clean_ascii", "")
            toks_a = set(re.findall(r"[a-z0-9]+", txt_a))
            toks_b = set(re.findall(r"[a-z0-9]+", txt_b))

            def _absent_in(cand: str, target_toks: Set[str], target_txt: str) -> bool:
                if cand in target_toks or cand in target_txt:
                    return False
                # Typo tolerance: do not treat near-identical spellings (e.g. blistex vs blistexx) as absent
                for tk in target_toks:
                    if len(tk) >= 3 and _norm_edit_dist(cand, tk) <= 0.30:
                        return False
                return True

            # Case 2A: Asymmetric Known Brand vs Unseen Zero-Shot Brand (e.g., Klairs vs Caryophy)
            if set_ba and (not set_bb) and z_b:
                lbl_a = aa["brand_labels"][aa["brands"][0]]
                ub = next((c for c in z_b if _absent_in(c, toks_a, txt_a)), None)
                if ub and _absent_in(re.sub(r"[^a-z0-9]", "", lbl_a.lower()), toks_b, txt_b):
                    conflicts.append({
                        "code": "brand_mismatch_zeroshot",
                        "severity": "high",
                        "title": "Khác thương hiệu (Zero-Shot Entity)",
                        "detail": f"A: {lbl_a} ≠ B: {ub.upper() if len(ub) <= 3 else ub.title()}",
                    })
                    penalty = max(penalty, 0.85)
                    brand_conflict_found = True
            elif set_bb and (not set_ba) and z_a:
                lbl_b = ab["brand_labels"][ab["brands"][0]]
                ua = next((c for c in z_a if _absent_in(c, toks_b, txt_b)), None)
                if ua and _absent_in(re.sub(r"[^a-z0-9]", "", lbl_b.lower()), toks_a, txt_a):
                    conflicts.append({
                        "code": "brand_mismatch_zeroshot",
                        "severity": "high",
                        "title": "Khác thương hiệu (Zero-Shot Entity)",
                        "detail": f"A: {ua.upper() if len(ua) <= 3 else ua.title()} ≠ B: {lbl_b}",
                    })
                    penalty = max(penalty, 0.85)
                    brand_conflict_found = True
            # Case 2B: Both sides carry unseen Zero-Shot Brands (e.g., SVR vs Isis, Blistex vs Burt, Spigen vs Nillkin)
            elif (not set_ba) and (not set_bb) and z_a and z_b:
                shared_z = set(z_a) & set(z_b)
                if shared_z:
                    zb = next(iter(shared_z))
                    matches.append(f"Cùng thương hiệu (Zero-Shot): {zb.upper() if len(zb) <= 3 else zb.title()}")
                else:
                    ua = next((c for c in z_a if _absent_in(c, toks_b, txt_b)), None)
                    ub = next((c for c in z_b if _absent_in(c, toks_a, txt_a)), None)
                    if ua and ub and _norm_edit_dist(ua, ub) > 0.30:
                        conflicts.append({
                            "code": "brand_mismatch_zeroshot",
                            "severity": "high",
                            "title": "Khác thương hiệu (Zero-Shot Entity)",
                            "detail": f"A: {ua.upper() if len(ua) <= 3 else ua.title()} ≠ B: {ub.upper() if len(ub) <= 3 else ub.title()}",
                        })
                        penalty = max(penalty, 0.84)
                        brand_conflict_found = True
        _ = brand_conflict_found

        # 0. Accessory / Replacement Part vs Main Product Asymmetry (cross-domain!)
        acc_a, acc_b = aa["accessory_head"], ab["accessory_head"]
        if bool(acc_a) != bool(acc_b):
            conflicts.append({
                "code": "accessory_vs_main",
                "severity": "high",
                "title": "Phụ kiện / Linh kiện thay thế ≠ Sản phẩm chính",
                "detail": f"A: {acc_a or 'Sản phẩm chính'} ≠ B: {acc_b or 'Sản phẩm chính'}",
            })
            penalty = max(penalty, 0.88)

        # 1. Primary Product Type Contradiction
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

        # 2. Mutually Exclusive Variant Contradiction within the SAME variant group (formula, flavor, sugar, bean, style, switch)
        for gname in set(aa["variant_groups"].keys()) & set(ab["variant_groups"].keys()):
            va_set = set(aa["variant_groups"][gname])
            vb_set = set(ab["variant_groups"][gname])
            if va_set and vb_set and not (va_set & vb_set):
                lbl_a = aa["variant_labels"][aa["variant_groups"][gname][0]]
                lbl_b = ab["variant_labels"][ab["variant_groups"][gname][0]]
                conflicts.append({
                    "code": f"variant_{gname}",
                    "severity": "high",
                    "title": "Khác phiên bản / hương vị / công thức",
                    "detail": f"A: {lbl_a} ≠ B: {lbl_b}",
                })
                penalty = max(penalty, 0.82)

        # 2b. Explicit Selected Variant Tag Contradiction ([Phân loại: X] vs [Phân loại: Y])
        vta, vtb = aa.get("variant_tag", ""), ab.get("variant_tag", "")
        if vta and vtb and vta != vtb and (vta not in vtb and vtb not in vta):
            conflicts.append({
                "code": "selected_variant",
                "severity": "high",
                "title": "Khác phân loại hàng (Loại đã chọn)",
                "detail": f"A: {vta} ≠ B: {vtb}",
            })
            penalty = max(penalty, 0.80)

        # 2c. Universal Product Edition / Tier Contradiction (e.g. iPhone 15 vs 15 Pro, S24 vs S24 Ultra, 4 Compact vs 4 Pro)
        ti_a, ti_b = set(aa["tiers"]), set(ab["tiers"])
        if ti_a != ti_b:
            if ti_a and ti_b and not (ti_a & ti_b):
                conflicts.append({
                    "code": "edition_tier",
                    "severity": "high",
                    "title": "Khác phân khúc / phiên bản (Edition Tier)",
                    "detail": f"A: {', '.join(sorted(ti_a)).upper()} ≠ B: {', '.join(sorted(ti_b)).upper()}",
                })
                penalty = max(penalty, 0.82)
            elif (ti_a ^ ti_b) and not (ti_a & ti_b) and aa["word_count"] >= 4 and ab["word_count"] >= 4:
                # Asymmetric tier when ONE side has no tier (e.g. "iPhone 15 128GB" vs "iPhone 15 Pro 128GB", "S24 5G" vs "S24 Ultra 5G").
                # Exclude generic descriptive words like "mini" when a specific exact model code already matches both sides!
                major_tiers = {"pro", "pro_max", "ultra", "plus", "max", "compact", "se", "fe", "ti"}
                diff_major = (ti_a ^ ti_b) & major_tiers
                if diff_major:
                    conflicts.append({
                        "code": "edition_tier_asymmetric",
                        "severity": "high",
                        "title": "Khác phiên bản chuẩn vs nâng cấp (Tier)",
                        "detail": f"A: {', '.join(sorted(ti_a)).upper() or 'Bản tiêu chuẩn'} ≠ B: {', '.join(sorted(ti_b)).upper() or 'Bản tiêu chuẩn'}",
                    })
                    penalty = max(penalty, 0.80)

        # 3. Universal Numeric Specs (with multi-value RAM+SSD disambiguation!)
        for sk in set(aa["specs"].keys()) & set(ab["specs"].keys()):
            lbl, vals_a = aa["specs"][sk]
            _, vals_b = ab["specs"][sk]
            if _specs_conflict(vals_a, vals_b, tol=0.10):
                va_str = ", ".join(f"{v:g}" for v in vals_a)
                vb_str = ", ".join(f"{v:g}" for v in vals_b)
                unit = sk.split("_")[-1].upper()
                conflicts.append({
                    "code": f"spec_{sk}",
                    "severity": "high",
                    "title": f"Khác {lbl.lower()}",
                    "detail": f"A: {va_str} {unit} ≠ B: {vb_str} {unit}",
                })
                penalty = max(penalty, 0.82)
            else:
                unit = sk.split("_")[-1].upper()
                matches.append(f"Cùng {lbl.lower()}: {', '.join(f'{v:g}' for v in vals_a)} {unit}")

        # 3a. Combo / Multi-Pack vs Single Unit Contradiction (e.g. "Combo 2 chai CeraVe 473ml" != "1 chai CeraVe 473ml")
        bqa = aa.get("bundle_qty")
        bqb = ab.get("bundle_qty")
        has_pack_a = "pack_count" in aa["specs"]
        has_pack_b = "pack_count" in ab["specs"]
        if bqa is not None and bqb is not None and bqa != bqb:
            conflicts.append({
                "code": "combo_quantity",
                "severity": "high",
                "title": "Khác số lượng Combo / Bộ sản phẩm",
                "detail": f"A: Bộ {bqa} ≠ B: Bộ {bqb}",
            })
            penalty = max(penalty, 0.85)
        elif (bqa is not None) != (bqb is not None) and (not has_pack_a) and (not has_pack_b):
            if aa["word_count"] >= 3 and ab["word_count"] >= 3:
                conflicts.append({
                    "code": "combo_vs_single",
                    "severity": "high",
                    "title": "Khác quy cách Combo nhiều sản phẩm vs Mua lẻ",
                    "detail": f"A: {'Combo/Bộ ' + str(bqa) if bqa else 'Lẻ 1 sản phẩm'} ≠ B: {'Combo/Bộ ' + str(bqb) if bqb else 'Lẻ 1 sản phẩm'}",
                })
                penalty = max(penalty, 0.84)
        elif bqa is not None and bqb is not None and bqa == bqb:
            matches.append(f"Cùng quy cách Combo/Bộ: {bqa} sản phẩm")

        # 3b. Shoe & Apparel Size Contradiction
        for sz_k, sz_lbl in [("size_shoe", "cỡ giày"), ("size_apparel", "kích cỡ áo/mũ")]:
            sa = set(aa["sizes"].get(sz_k, []))
            sb = set(ab["sizes"].get(sz_k, []))
            if sa and sb and not (sa & sb):
                conflicts.append({
                    "code": sz_k,
                    "severity": "high",
                    "title": f"Khác {sz_lbl}",
                    "detail": f"A: Size {', '.join(sorted(sa))} ≠ B: Size {', '.join(sorted(sb))}",
                })
                penalty = max(penalty, 0.82)
            elif sa and sb and (sa & sb):
                matches.append(f"Cùng {sz_lbl}: Size {next(iter(sa & sb))}")

        # 4. Universal Model Code Contradiction (same prefix OR disjoint model codes under same product type)
        model_conflict_added = False
        for pref in set(aa["models"].keys()) & set(ab["models"].keys()):
            ma, mb = set(aa["models"][pref]), set(ab["models"][pref])
            if not _model_sets_overlap(ma, mb):
                conflicts.append({
                    "code": "model_code",
                    "severity": "high",
                    "title": "Khác mã model / phân loại SKU",
                    "detail": f"A: {', '.join(sorted(ma))} ≠ B: {', '.join(sorted(mb))}",
                })
                penalty = max(penalty, 0.85)
                model_conflict_added = True
            else:
                matches.append(f"Khớp mã model: {', '.join(sorted(ma & mb) or sorted(ma)[:1])}")

        # Cross-prefix model code contradiction when both share the same product type (e.g. Yamaha F310 vs C40)
        if not model_conflict_added and (set_ta & set_tb):
            all_ma, all_mb = set(aa["all_models"]), set(ab["all_models"])
            # Filter out compound family duplicates
            core_ma = {c for c in all_ma if "_" not in c}
            core_mb = {c for c in all_mb if "_" not in c}
            if core_ma and core_mb and not _model_sets_overlap(core_ma, core_mb):
                # Only trigger if titles don't share another strong model identifier
                if not _model_sets_overlap(all_ma, all_mb):
                    conflicts.append({
                        "code": "model_code_cross",
                        "severity": "high",
                        "title": "Khác mã dòng sản phẩm (Model Code)",
                        "detail": f"A: {', '.join(sorted(core_ma)[:2])} ≠ B: {', '.join(sorted(core_mb)[:2])}",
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
            penalty = max(penalty, 0.72)

    # 6. Universal Multi-Band Packaging Chromatic Divergence (all 5 HSV color bands, not just green_teal!)
    color_note = ""
    bands_a = extract_packaging_color_bands(img_a)
    bands_b = extract_packaging_color_bands(img_b)
    if bands_a and bands_b:
        band_labels = {
            "red_orange": "đỏ/cam",
            "yellow": "vàng",
            "green_teal": "xanh lá/ngọc",
            "blue": "xanh dương",
            "purple_pink": "tím/hồng",
        }
        strongest_band = ""
        strongest_ratio = 0.0
        va_best, vb_best = 0.0, 0.0
        for bkey in band_labels:
            va = bands_a.get(bkey, 0.0)
            vb = bands_b.get(bkey, 0.0)
            hi, lo = max(va, vb), min(va, vb)
            if hi >= 0.035 and lo <= 0.010 and (hi / max(lo, 0.001)) >= 5.0:
                ratio = hi / max(lo, 0.001)
                if ratio > strongest_ratio:
                    strongest_ratio = ratio
                    strongest_band = bkey
                    va_best, vb_best = va, vb
        # Also preserve original high-sensitivity green_teal check (>=2.5% vs <=1.0%)
        if not strongest_band:
            ga, gb = bands_a.get("green_teal", 0.0), bands_b.get("green_teal", 0.0)
            if (gb >= 0.025 and ga <= 0.010 and gb / max(ga, 0.001) >= 5.0) or (
                ga >= 0.025 and gb <= 0.010 and ga / max(gb, 0.001) >= 5.0
            ):
                strongest_band = "green_teal"
                va_best, vb_best = ga, gb

        if strongest_band:
            color_note = (
                f"Phát hiện chênh lệch mảng màu {band_labels[strongest_band]} trên bao bì "
                f"(A: {va_best*100:.1f}% vs B: {vb_best*100:.1f}%)"
            )
            both_titles_present = bool((title_a or "").strip()) and bool((title_b or "").strip())
            if conflicts or (
                both_titles_present
                and cos_txt is not None
                and 0.01 < cos_txt < 0.55
                and not aa["empty"]
                and not ab["empty"]
            ):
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
    """Combine neural probability with Stage 3 domain-agnostic SKU conflict audit."""
    if not audit.get("has_conflict"):
        return float(neural_prob)
    pen = float(audit.get("penalty", 0.0))
    return round(float(neural_prob) * (1.0 - pen), 4)
