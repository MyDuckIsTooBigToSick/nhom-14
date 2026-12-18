"""Isolated Unit Tests for Part 3: Domain-Agnostic Attribute & Structural Conflict Reasoner."""

from __future__ import annotations

from src.attribute_verifier import apply_sku_calibration, extract_text_attributes, verify_sku_consistency
from src.ood_benchmark import get_ood_unseen_domain_pairs


def test_multivalue_ram_storage_bug_fixed():
    # Original verifier saw 512GB == 512GB and missed 16GB vs 8GB RAM!
    aud = verify_sku_consistency(
        "Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB",
        "Laptop Asus Vivobook 15 X1504ZA i5-1235U 8GB 512GB",
    )
    assert aud["has_conflict"], f"Failed to detect 16GB vs 8GB RAM difference: {aud}"
    assert any(c["code"] == "spec_storage_gb" for c in aud["conflicts"])

    # Same RAM+SSD in reversed order MUST NOT conflict
    aud_ok = verify_sku_consistency(
        "Samsung Galaxy S24 Ultra 5G 12GB 256GB Chính Hãng",
        "dien thoai samsung s24 ultra 256gb ram 12gb 5g chinh hang",
    )
    assert not aud_ok["has_conflict"], f"False conflict on reordered RAM/SSD: {aud_ok}"


def test_edition_tier_and_accessory_asymmetry():
    # Asymmetric edition tier
    aud1 = verify_sku_consistency(
        "Điện thoại Apple iPhone 15 128GB Chính Hãng VN/A",
        "Điện thoại Apple iPhone 15 Pro 128GB Chính Hãng VN/A",
    )
    assert aud1["has_conflict"]
    assert any("edition_tier" in c["code"] for c in aud1["conflicts"])

    # Distinct tiers: Compact vs Pro
    aud2 = verify_sku_consistency(
        "Máy lọc không khí Xiaomi Smart Air Purifier 4 Compact",
        "Máy lọc không khí Xiaomi Smart Air Purifier 4 Pro",
    )
    assert aud2["has_conflict"]

    # Accessory vs Main Device across completely unseen domains
    for main_t, acc_t in [
        ("Máy in laser trắng đen Canon LBP 2900", "Hộp mực in 12A dùng cho máy in Canon LBP 2900 HP 1020"),
        ("Máy lọc không khí Xiaomi Smart Air Purifier 4 Compact", "Lõi lọc không khí thay thế cho Xiaomi Air Purifier 4 Compact"),
        ("Camera hành trình ô tô 70mai Pro Plus A500S", "Dây nguồn Hardwire Kit UP02 cho camera hành trình 70mai A500S"),
    ]:
        aud = verify_sku_consistency(main_t, acc_t)
        assert aud["has_conflict"], f"Failed to catch accessory-vs-main conflict: {main_t} vs {acc_t}"
        assert any(c["code"] in {"accessory_vs_main", "product_type"} for c in aud["conflicts"])


def test_cross_domain_model_codes_sizes_flavors_and_ocr():
    # Split vs joined model codes & slash region suffix MUST NOT conflict
    for ta, tb in [
        ("Máy in laser trắng đen Canon LBP 2900 chính hãng", "[MALL] Canon LBP2900 máy in văn phòng laser đơn sắc"),
        ("Nồi chiên không dầu Philips HD9252/90 4.1 Lít 1400W", "[FREESHIP] NCKD Philips HD9252 4.1L 1400W"),
        ("Máy tính khoa học Casio FX-580VN X chính hãng", "Casio FX580VNX máy tính học sinh chính hãng"),
    ]:
        aud = verify_sku_consistency(ta, tb)
        assert not aud["has_conflict"], f"False conflict on valid cross-seller positive: {ta} vs {tb} -> {aud}"

    # Hard siblings MUST conflict across unseen domains
    for ta, tb in [
        ("Giày Nike Air Force 1 Low Trắng Size 40", "Giày Nike Air Force 1 Low Trắng Size 42"),
        ("Áo khoác gió Uniqlo UV Protection Size M", "Áo khoác gió Uniqlo UV Protection Size XL"),
        ("Whey Protein ON Gold Standard 5lbs vị Socola", "Whey Protein ON Gold Standard 5lbs vị Vani"),
        ("Sữa tươi TH True Milk ít đường 180ml", "Sữa tươi TH True Milk không đường 180ml"),
        ("Cà phê hạt Arabica Cầu Đất 500g", "Cà phê hạt Robusta Buôn Ma Thuột 500g"),
        ("Thùng 24 lon bia Heineken Silver 330ml", "Lốc 6 lon bia Heineken Silver 330ml"),
        ("Đàn Guitar Acoustic Yamaha F310", "Đàn Guitar Classic Yamaha C40"),
        ("Bàn phím cơ Keychron K2 Pro Red Switch", "Bàn phím cơ Keychron K8 Pro Red Switch"),
    ]:
        aud = verify_sku_consistency(ta, tb)
        assert aud["has_conflict"], f"Missed hard sibling conflict: {ta} vs {tb}"

    # OCR-augmented conflict detection when titles are vague
    aud_ocr = verify_sku_consistency(
        "Tai nghe Sony",
        "Tai nghe Sony",
        ocr_a="SONY WH-1000XM5 30H ANC",
        ocr_b="SONY WH-1000XM4 30H ANC",
    )
    assert aud_ocr["has_conflict"], f"OCR failed to flag XM5 vs XM4 conflict: {aud_ocr}"
    assert apply_sku_calibration(0.95, aud_ocr) < 0.25


def test_full_64_ood_pairs_precision_and_zero_false_conflict():
    pairs = get_ood_unseen_domain_pairs()
    pos_false_conflicts = []
    neg_caught = 0
    neg_total = 0

    for p in pairs:
        aud = verify_sku_consistency(p.title_a, p.title_b)
        if p.label == 1:
            if aud["has_conflict"]:
                pos_false_conflicts.append((p.pair_id, p.title_a, p.title_b, aud["conflicts"]))
        else:
            neg_total += 1
            if aud["has_conflict"]:
                neg_caught += 1

    print(f"\n[Part 3 OOD Verifier] Pos false-conflict: {len(pos_false_conflicts)}/32 | Neg hard-siblings caught: {neg_caught}/{neg_total}")
    assert len(pos_false_conflicts) == 0, f"Unexpected false conflicts on positive paraphrases: {pos_false_conflicts}"
    assert neg_caught / neg_total >= 0.90, f"Expected >=90% hard sibling catch rate on 8 unseen domains, got {neg_caught}/{neg_total}"
