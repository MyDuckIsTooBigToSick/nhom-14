"""Isolated Tests for Part 2: Packaging OCR & Multilingual Cross-Encoder Reranker."""

from __future__ import annotations

from src.cross_reranker import (
    MultilingualCrossReranker,
    canonicalize_vn_title,
    compute_lexical_alignment_features,
)
from src.ood_benchmark import (
    evaluate_matcher_on_ood,
    get_ocr_visual_rescue_pairs,
    get_ood_unseen_domain_pairs,
    make_packaging_card,
)
from src.packaging_ocr import PackagingOCR


def test_canonicalization_and_lexical_alignment_domain_agnostic():
    # Synonyms, diacritics, and split/joined model codes across unseen domains
    f_pos = compute_lexical_alignment_features(
        "Máy in laser trắng đen Canon LBP 2900 chính hãng",
        "[MALL] Canon LBP2900 máy in văn phòng laser đơn sắc mới 100%",
    )
    f_neg = compute_lexical_alignment_features(
        "Máy in laser trắng đen Canon LBP 2900",
        "Máy in laser trắng đen Canon LBP 6030",
    )
    assert "lbp2900" in canonicalize_vn_title("Canon LBP 2900")
    assert f_pos["alnum_overlap"] > f_neg["alnum_overlap"]
    assert f_pos["alnum_conflict_ratio"] < f_neg["alnum_conflict_ratio"]

    # Unaccented + abbreviation cross-seller positive
    f_para = compute_lexical_alignment_features(
        "Nồi chiên không dầu Philips HD9252/90 4.1 Lít 1400W Chính Hãng",
        "[FREESHIP] NCKD Philips HD9252 4.1L công suất 1400W",
    )
    assert f_para["lexical_score"] >= 0.55, f"Expected strong lexical score on paraphrase, got {f_para}"


def test_packaging_ocr_reads_product_labels_and_filters_promo():
    ocr = PackagingOCR()
    assert ocr.available, "rapidocr-onnxruntime must be available in .venv"

    card_clean = make_packaging_card("SONY", "WH-1000XM5", "30H ANC", add_promo_overlay=False)
    card_banner = make_packaging_card("SONY", "WH-1000XM5", "30H ANC", add_promo_overlay=True)

    r1 = ocr.extract_text(card_clean, filter_promo=True)
    r2 = ocr.extract_text(card_banner, filter_promo=True)
    assert "sony" in r1["clean_text"].lower()
    assert "xm5" in r1["clean_text"].lower() or "1000" in r1["clean_text"].lower()
    assert "flash sale" not in r2["clean_text"].lower(), f"Promo banner leaked into OCR: {r2['clean_text']}"

    # Verify cache hit on second call
    r1_cached = ocr.extract_text(card_clean, filter_promo=True)
    assert r1_cached["cached"] is True

    # Missing title rescue via augment_title
    enriched, ocr_txt = ocr.augment_title("", card_banner)
    assert len(enriched) > 4 and "sony" in enriched.lower()


def test_cross_encoder_loads_and_ranks_unseen_ood_domains():
    reranker = MultilingualCrossReranker()
    assert reranker.available, "Multilingual Cross-Encoder must load cleanly"

    pairs = get_ood_unseen_domain_pairs()
    scored = reranker.score_pairs([(p.title_a, p.title_b) for p in pairs], batch_size=16, symmetric=True)
    score_map = {p.pair_id: s["combined_text_prob"] for p, s in zip(pairs, scored)}
    rep = evaluate_matcher_on_ood(pairs, lambda p: score_map[p.pair_id], threshold=0.50)

    print(f"\n[Part 2 Cross-Encoder OOD] {rep['overall']}")
    # Even BEFORE Part 3 Verifier, Cross-Encoder + lexical alignment should have strong ranking AUC on unseen domains
    assert rep["overall"]["auc"] >= 0.78, f"Expected OOD AUC >= 0.78, got {rep['overall']}"
    assert rep["overall"]["paraphrase_recall"] >= 0.80, f"Expected paraphrase recall >= 0.80, got {rep['overall']}"

    # Verify OCR rescues missing-title visual pair
    ocr = PackagingOCR()
    ocr_pairs = get_ocr_visual_rescue_pairs()
    p_missing = ocr_pairs[0]
    ta, _ = ocr.augment_title(p_missing.title_a, p_missing.img_a)
    tb, _ = ocr.augment_title(p_missing.title_b, p_missing.img_b)
    s_miss = reranker.score_one(ta, tb)
    assert s_miss["combined_text_prob"] >= 0.55, f"Expected OCR to rescue missing-title match, got {s_miss} ({ta} | {tb})"
