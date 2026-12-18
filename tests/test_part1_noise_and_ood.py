"""Isolated Unit & Sanity Tests for Part 1: Noise Engine Repair & OOD Benchmark Harness."""

from __future__ import annotations

import random

import numpy as np
from PIL import Image

from src.noise_engine import (
    apply_domain_cue_scaler,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    fit_domain_cue_scalers,
    strip_vn_diacritics,
)
from src.ood_benchmark import (
    compute_ece,
    compute_ood_metrics,
    evaluate_matcher_on_ood,
    get_ocr_visual_rescue_pairs,
    get_ood_unseen_domain_pairs,
)


def _make_non_trivial_image(size=(224, 224)) -> Image.Image:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for y in range(size[1]):
        arr[y, :, 0] = int(255 * y / size[1])
    for x in range(size[0]):
        arr[:, x, 1] = int(255 * x / size[0])
    arr[60:160, 60:160, 2] = 220
    return Image.fromarray(arr, mode="RGB")


def test_corrupt_image_crop_mode_actually_transforms():
    img = _make_non_trivial_image()
    out, mode = corrupt_image(img, random.Random(42), mode="crop", severity=0.85)
    assert mode == "crop", f"Expected mode='crop', got {mode!r}"
    diff = np.abs(np.asarray(img, dtype=np.float32) - np.asarray(out, dtype=np.float32)).mean()
    assert diff > 2.0, f"crop mode silently returned near-identical image (mean diff={diff})"


def test_corrupt_image_all_modes_valid():
    img = _make_non_trivial_image()
    for m in ["blur", "banner", "occlusion", "crop", "missing", "mixed"]:
        out, chosen = corrupt_image(img, random.Random(123), mode=m, severity=0.85)
        assert isinstance(out, Image.Image)
        assert out.size == img.size
        if m != "mixed":
            assert chosen == m
        else:
            assert chosen in {"blur", "banner", "occlusion", "crop", "missing"}


def test_corrupt_text_truncate_and_vn_rewrite_modes():
    sample = "Nồi chiên không dầu Philips HD9252 4.1 Lít 1400W Chính Hãng"
    # 1. truncate must shorten text (previously silently returned clean!)
    out_t, m_t = corrupt_text(sample, random.Random(7), mode="truncate", severity=0.85)
    assert m_t == "truncate"
    assert 0 < len(out_t.split()) < len(sample.split())

    # 2. diacritic_drop must strip accents
    assert strip_vn_diacritics("Đường sắt Việt Nam") == "Duong sat Viet Nam"
    out_d, m_d = corrupt_text(sample, random.Random(1), mode="diacritic_drop", severity=0.85)
    assert m_d == "diacritic_drop"
    assert out_d != sample

    # 3. reorder must preserve words but change order
    out_r, m_r = corrupt_text(sample, random.Random(9), mode="reorder", severity=0.85)
    assert m_r == "reorder"
    assert sorted(out_r.split()) == sorted(sample.split())
    assert out_r != sample

    # 4. seller_rewrite must alter phrasing while keeping numeric specs
    out_s, m_s = corrupt_text(sample, random.Random(11), mode="seller_rewrite", severity=0.85)
    assert m_s == "seller_rewrite"
    assert out_s != sample
    assert "1400W" in out_s or "1400w" in out_s.lower()


def test_domain_cue_scaler_numerical_stability():
    imgs = [_make_non_trivial_image() for _ in range(8)]
    txts = ["Sữa rửa mặt tạo bọt 473ml", "iPhone 15 128GB", "", "[FREESHIP] Laptop Asus 16GB"] * 2
    qi = np.stack([compute_image_quality_cues(im) for im in imgs])
    qt = np.stack([compute_text_quality_cues(t) for t in txts])
    sc = fit_domain_cue_scalers(qi, qt)
    zi = apply_domain_cue_scaler(qi, sc["img_mean"], sc["img_scale"])
    zt = apply_domain_cue_scaler(qt, sc["txt_mean"], sc["txt_scale"])
    assert np.isfinite(zi).all() and np.isfinite(zt).all()
    assert float(np.max(np.abs(zi))) <= 6.0 and float(np.max(np.abs(zt))) <= 6.0


def test_ood_benchmark_structure_and_calibration():
    pairs = get_ood_unseen_domain_pairs()
    assert len(pairs) == 64
    domains = {p.domain for p in pairs}
    assert len(domains) == 8
    pos = sum(p.label == 1 for p in pairs)
    neg = sum(p.label == 0 for p in pairs)
    assert pos == 32 and neg == 32

    ocr_pairs = get_ocr_visual_rescue_pairs()
    assert len(ocr_pairs) == 4
    assert all(p.img_a is not None and p.img_b is not None for p in ocr_pairs)

    # Perfect oracle should get AUC=1.0, F1=1.0, ECE=0.0
    rep = evaluate_matcher_on_ood(pairs, lambda p: 1.0 if p.label == 1 else 0.0)
    assert rep["overall"]["auc"] == 1.0
    assert rep["overall"]["f1"] == 1.0
    assert rep["overall"]["sibling_fpr"] == 0.0
    assert rep["overall"]["ece"] == 0.0

    # Overconfident wrong model should have high ECE
    ece_bad = compute_ece(np.array([1, 0, 1, 0]), np.array([0.01, 0.99, 0.01, 0.99]))
    assert ece_bad > 0.95
