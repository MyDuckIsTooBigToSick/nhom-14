"""Isolated Tests for Part 4: NAM-PM v2 Architecture, Calibration, OOD Uncertainty & LOCO Generalization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import CHECKPOINT_DIR, EMBED_DIM, RESULTS_DIR
from src.models import NAMPM, NAMPMv2, fit_temperature_scaling


def test_nampm_v2_parameter_efficiency_and_forward_shapes():
    v1 = NAMPM(EMBED_DIM, 6, 256)
    v2 = NAMPMv2(EMBED_DIM, 6, bottleneck=64, hidden_dim=64)
    p1 = sum(p.numel() for p in v1.parameters())
    p2 = sum(p.numel() for p in v2.parameters())
    # v2 must be dramatically more compact than v1 (~110K vs ~1.4M) to prevent T0 memorization
    assert p2 < p1 * 0.20, f"Expected v2 params ({p2}) < 20% of v1 ({p1})"

    B = 8
    e = torch.nn.functional.normalize(torch.randn(B, EMBED_DIM), dim=-1)
    q = torch.randn(B, 6)
    cf = torch.rand(B, 6)
    out = v2(e, e, e, e, q, q, q, q, cf)
    for k in ("logit", "raw_logit", "prob", "g_img", "g_txt", "g_cross", "uncertainty", "disagreement"):
        assert out[k].shape == (B,), f"Wrong shape for {k}: {out[k].shape}"
    assert torch.allclose(out["g_img"] + out["g_txt"], torch.ones(B), atol=1e-4)
    assert ((out["prob"] >= 0.0) & (out["prob"] <= 1.0)).all()
    assert ((out["uncertainty"] >= 0.0) & (out["uncertainty"] <= 1.0)).all()

    # Verify strict permutation symmetry: NAMPMv2(A, B) == NAMPMv2(B, A)!
    v2.eval()
    ea = torch.nn.functional.normalize(torch.randn(4, EMBED_DIM), dim=-1)
    eb = torch.nn.functional.normalize(torch.randn(4, EMBED_DIM), dim=-1)
    qa = torch.randn(4, 6)
    qb = torch.randn(4, 6)
    cf4 = torch.rand(4, 6)
    with torch.inference_mode():
        o_ab = v2(ea, eb, ea, eb, qa, qb, qa, qb, cf4)
        o_ba = v2(eb, ea, eb, ea, qb, qa, qb, qa, cf4)
    assert torch.allclose(o_ab["prob"], o_ba["prob"], atol=1e-5), "NAMPMv2 must be strictly permutation-symmetric!"
    assert torch.allclose(o_ab["g_img"], o_ba["g_img"], atol=1e-5)


def test_temperature_scaling_reduces_nll():
    model = NAMPMv2(EMBED_DIM, 6)
    # Simulate severely overconfident raw logits
    raw_logits = torch.tensor([8.0, -8.0, 6.0, -6.0, 5.0, -5.0, 4.0, -4.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0])  # 2 errors among overconfident predictions!
    nll_before = float(torch.nn.functional.binary_cross_entropy_with_logits(raw_logits, targets))
    temp = fit_temperature_scaling(model, raw_logits, targets)
    nll_after = float(torch.nn.functional.binary_cross_entropy_with_logits(raw_logits / temp, targets))
    assert temp > 1.2, f"Expected temperature > 1.2 for overconfident logits, got {temp}"
    assert nll_after < nll_before, f"Expected NLL drop: {nll_before} -> {nll_after}"


def test_part4_trained_checkpoint_and_generalization_metrics():
    ckpt_path = CHECKPOINT_DIR / "M8_NAM_PM_v2.pt"
    rep_path = RESULTS_DIR / "part4_generalization_report.json"
    assert ckpt_path.exists(), "Run `python -m src.train_generalized` first to produce M8_NAM_PM_v2.pt"
    assert rep_path.exists(), "Missing part4_generalization_report.json"

    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    # 1. Standard unseen-product Lazada VN test stays strong & well-calibrated
    unseen_full = rep["vn_unseen_product_split"]["unseen_test_full"]
    assert unseen_full["auc"] >= 0.94, f"Unseen VN AUC too low: {unseen_full}"
    assert unseen_full["f1"] >= 0.86, f"Unseen VN F1 too low: {unseen_full}"
    assert unseen_full["ece"] <= 0.08, f"Expected calibrated ECE <= 0.08, got {unseen_full}"

    # 2. LOCO (Leave-One-Category-Out): v2 MUST beat v1 on completely unseen category!
    loco = rep["loco_unseen_category_benchmark"]
    assert loco["v2_new_neural"]["auc"] > loco["v1_old_nampm"]["auc"], f"v2 must beat v1 on LOCO AUC: {loco}"
    assert loco["v2_new_full"]["f1"] > loco["v1_old_nampm"]["f1"], f"v2 must beat v1 on LOCO F1: {loco}"

    # 3. 8-Domain Out-of-T0 Stress Benchmark: massive improvement over v1!
    ood = rep["ood_8domain_benchmark"]
    assert ood["v2_new_full"]["auc"] >= 0.92, f"Expected OOD 8-domain AUC >= 0.92, got {ood}"
    assert ood["v2_new_full"]["f1"] >= 0.88, f"Expected OOD 8-domain F1 >= 0.88, got {ood}"
    assert ood["v2_new_full"]["f1"] > ood["v1_old_nampm"]["f1"] + 0.15, f"Expected >+15% F1 over v1 on OOD: {ood}"
    assert ood["v2_new_full"]["sibling_fpr"] <= 0.12, f"Expected low OOD sibling FPR <= 0.12, got {ood}"
