"""Isolated Tests for Part 5: Live Data Lake, Active Learning, Autonomous Harvesting & Continual Learning."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from src.config import EMBED_DIM
from src.continual_learning import (
    LiveDataLake,
    compute_ood_score,
    pack_pair_feature_dict,
)
from src.cross_reranker import compute_lexical_alignment_features
from src.models import NAMPMv2


class _FastLexicalRerankerStub:
    """Deterministic lightweight reranker stub for fast isolated Part 5 continual-learning tests."""

    def score_pairs(self, pairs, batch_size=32, symmetric=True):
        out = []
        for a, b in pairs:
            lf = compute_lexical_alignment_features(a, b)
            ce_p = min(0.98, max(0.02, 0.15 + 0.90 * lf["lexical_score"]))
            comb = 0.58 * ce_p + 0.42 * lf["lexical_score"]
            out.append({"ce_logit": 0.0, "ce_prob": ce_p, "combined_text_prob": comb, **lf})
        return out


def _synth_domain_batch(rng: np.random.Generator, n: int, shift_vec: np.ndarray, hard_domain: bool = False):
    """Generate synthetic domain pairs with controlled visual/text/cross-encoder distributions."""
    e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2, cf, ys = [], [], [], [], [], [], [], [], [], []
    for k in range(n):
        y = 1.0 if k % 2 == 0 else 0.0
        base_i = rng.normal(size=EMBED_DIM).astype(np.float32) + shift_vec
        base_i /= np.linalg.norm(base_i) + 1e-8
        base_t = rng.normal(size=EMBED_DIM).astype(np.float32) + shift_vec
        base_t /= np.linalg.norm(base_t) + 1e-8

        if y > 0.5:
            # In a hard new domain T1, visual embeddings may differ more (different camera/angle) while cross-encoder & text align
            noise_i = 0.55 if hard_domain else 0.25
            i2 = base_i + noise_i * rng.normal(size=EMBED_DIM).astype(np.float32)
            t2 = base_t + 0.22 * rng.normal(size=EMBED_DIM).astype(np.float32)
            ce_p = float(rng.uniform(0.75, 0.96))
            jacc = float(rng.uniform(0.50, 0.85))
            al_ov = float(rng.uniform(0.70, 1.0))
            al_cf = float(rng.uniform(0.0, 0.10))
        else:
            # Hard sibling negative: similar visuals, diverging cross/alnum codes!
            i2 = (base_i + 0.20 * rng.normal(size=EMBED_DIM).astype(np.float32)) if hard_domain else (rng.normal(size=EMBED_DIM).astype(np.float32) + shift_vec)
            t2 = rng.normal(size=EMBED_DIM).astype(np.float32) + shift_vec
            ce_p = float(rng.uniform(0.08, 0.40))
            jacc = float(rng.uniform(0.10, 0.38))
            al_ov = float(rng.uniform(0.0, 0.35))
            al_cf = float(rng.uniform(0.45, 0.90))

        i2 /= np.linalg.norm(i2) + 1e-8
        t2 /= np.linalg.norm(t2) + 1e-8
        e_i1.append(base_i); e_i2.append(i2)
        e_t1.append(base_t); e_t2.append(t2)
        q_i1.append(np.array([0, 0.6, 0.5, 0.05, 0.1, 0.7], dtype=np.float32))
        q_i2.append(np.array([0, 0.6, 0.5, 0.05, 0.1, 0.7], dtype=np.float32))
        q_t1.append(np.array([0, 0.6, 0.7, 0.0, 0.2, 0.9], dtype=np.float32))
        q_t2.append(np.array([0, 0.6, 0.7, 0.0, 0.2, 0.9], dtype=np.float32))
        cf.append(np.array([ce_p, jacc, min(1.0, jacc + 0.15), min(1.0, jacc + 0.10), al_ov, al_cf], dtype=np.float32))
        ys.append(y)

    return {
        "e_i1": np.stack(e_i1), "e_i2": np.stack(e_i2),
        "e_t1": np.stack(e_t1), "e_t2": np.stack(e_t2),
        "q_i1": np.stack(q_i1), "q_i2": np.stack(q_i2),
        "q_t1": np.stack(q_t1), "q_t2": np.stack(q_t2),
        "cross_feats": np.stack(cf), "y": np.array(ys, dtype=np.float32),
    }


def test_unlimited_data_lake_and_ood_scoring():
    with tempfile.TemporaryDirectory() as td:
        lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        rng = np.random.default_rng(7)
        # Ingest 200 items -> verify NO 150-item truncation cap!
        proto = rng.normal(size=(20, EMBED_DIM)).astype(np.float32)
        proto /= np.linalg.norm(proto, axis=-1, keepdims=True) + 1e-8

        for i in range(200):
            v = rng.normal(size=EMBED_DIM).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-8
            ood = compute_ood_score(v, v, proto, proto)
            lake.ingest_item(
                item_id=f"live_{i}",
                title=f"Laptop Asus Vivobook Model {i} 16GB 512GB",
                e_img=v, e_txt=v,
                q_img=np.zeros(6, dtype=np.float32),
                q_txt=np.zeros(6, dtype=np.float32),
                page_url=f"https://shopee.vn/item-{i}",
                ood_score=ood,
            )

        stats = lake.get_stats()
        assert stats["lake_items"] == 200, f"Expected all 200 items retained (no 150 cap!), got {stats}"
        # An in-distribution prototype must have low OOD score; orthogonal vector must have high OOD score
        in_ood = compute_ood_score(proto[0], proto[0], proto, proto)
        far = -proto[0]
        far_ood = compute_ood_score(far, far, proto, proto)
        assert in_ood < far_ood and far_ood > 0.70


def test_autonomous_harvesting_active_learning_and_continual_update_no_forgetting():
    with tempfile.TemporaryDirectory() as td:
        lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        rng = np.random.default_rng(42)

        # 1. Autonomous harvesting on a brand-new unseen product batch (Laptops + Coffee)
        def _v(seed_arr):
            v = seed_arr.astype(np.float32)
            return v / (np.linalg.norm(v) + 1e-8)

        base_lap = rng.normal(size=EMBED_DIM)
        base_cof = rng.normal(size=EMBED_DIM)
        new_items = [
            {"title": "Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB SSD", "e_img": _v(base_lap), "e_txt": _v(base_lap)},
            {"title": "[CHÍNH HÃNG] Máy tính xách tay ASUS VivoBook 15 X1504ZA Core i5 1235U 16GB 512GB", "e_img": _v(base_lap + 0.05), "e_txt": _v(base_lap + 0.05)},
            {"title": "Laptop Asus Vivobook 15 X1504ZA i5-1235U 8GB 512GB SSD", "e_img": _v(base_lap + 0.08), "e_txt": _v(base_lap + 0.08)},
            {"title": "Cà phê hạt Arabica Cầu Đất gói 500g nguyên chất", "e_img": _v(base_cof), "e_txt": _v(base_cof)},
            {"title": "Hạt cà phê Arabica Cầu Đất 500gr rang mộc", "e_img": _v(base_cof + 0.04), "e_txt": _v(base_cof + 0.04)},
            {"title": "Cà phê hạt Arabica Cầu Đất gói 1kg nguyên chất", "e_img": _v(base_cof + 0.07), "e_txt": _v(base_cof + 0.07)},
        ]
        harv = lake.harvest_weak_pairs(new_items, _FastLexicalRerankerStub(), domain="new_t1_unseen")
        print(f"\n[Part 5 Autonomous Harvester] {harv}")
        assert harv["harvested_pos"] >= 2, f"Expected >=2 auto-harvested positives, got {harv}"
        assert harv["harvested_neg"] >= 2, f"Expected >=2 auto-harvested hard negatives, got {harv}"

        # 2. Continual Learning (T0 + T1) without forgetting T0!
        torch.manual_seed(42)
        scalers = {
            "img_mean": np.zeros(6, dtype=np.float32), "img_scale": np.ones(6, dtype=np.float32),
            "txt_mean": np.zeros(6, dtype=np.float32), "txt_scale": np.ones(6, dtype=np.float32),
        }
        t0_shift = np.zeros(EMBED_DIM, dtype=np.float32); t0_shift[:64] = 1.5
        t1_shift = np.zeros(EMBED_DIM, dtype=np.float32); t1_shift[64:128] = 1.5

        t0_rep = _synth_domain_batch(rng, 240, t0_shift, hard_domain=False)
        t0_hold = _synth_domain_batch(rng, 100, t0_shift, hard_domain=False)
        t1_train = _synth_domain_batch(rng, 36, t1_shift, hard_domain=True)
        t1_eval = _synth_domain_batch(rng, 40, t1_shift, hard_domain=True)

        replay_dict = {
            **{f"rep_{k if k != 'cross_feats' else 'cf'}": v for k, v in t0_rep.items()},
            **{f"hold_{k if k != 'cross_feats' else 'cf'}": v for k, v in t0_hold.items()},
        }

        # Pre-train model ONLY on T0 (simulating initial T0 checkpoint)
        model = NAMPMv2(EMBED_DIM, 6, bottleneck=32, hidden_dim=32, dropout=0.15)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(18):
            model.train()
            o = model(
                torch.from_numpy(t0_rep["e_i1"]), torch.from_numpy(t0_rep["e_i2"]),
                torch.from_numpy(t0_rep["e_t1"]), torch.from_numpy(t0_rep["e_t2"]),
                torch.from_numpy(t0_rep["q_i1"]), torch.from_numpy(t0_rep["q_i2"]),
                torch.from_numpy(t0_rep["q_t1"]), torch.from_numpy(t0_rep["q_t2"]),
                torch.from_numpy(t0_rep["cross_feats"]),
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(o["raw_logit"], torch.from_numpy(t0_rep["y"]))
            opt.zero_grad(); loss.backward(); opt.step()

        # Enqueue & resolve Active Learning feedback on T1
        lake_cl = LiveDataLake(lake_dir=Path(td) / "lake2", versions_dir=Path(td) / "vers2")
        for i in range(len(t1_train["y"])):
            blob = pack_pair_feature_dict(
                t1_train["e_i1"][i], t1_train["e_i2"][i],
                t1_train["e_t1"][i], t1_train["e_t2"][i],
                t1_train["q_i1"][i], t1_train["q_i2"][i],
                t1_train["q_t1"][i], t1_train["q_t2"][i],
                t1_train["cross_feats"][i],
            )
            qid = lake_cl.log_uncertain_pair(
                f"T1 Product A {i}", f"T1 Product B {i}",
                feat_blob=blob, pred_prob=0.48, uncertainty=0.92, ood_score=0.78, domain="t1_new",
            )
            assert qid is not None
            lake_cl.submit_feedback(
                f"T1 Product A {i}", f"T1 Product B {i}",
                label=int(t1_train["y"][i]), queue_id=qid, domain="t1_new",
            )

        assert len(lake_cl.get_active_learning_queue()) == 0, "All resolved queue items must be cleared"

        res = lake_cl.run_incremental_update(
            model=model,
            scalers=scalers,
            replay_dict=replay_dict,
            device="cpu",
            epochs=16,
            lr=1.5e-3,
            anchor_lambda=1e-2,
            eval_holdout_new=t1_eval,
        )
        print(f"\n[Part 5 Continual Update Result] {res}")
        assert res["updated"] is True, f"Expected continual update to be promoted, got {res}"
        assert res["t0_after"]["auc"] >= res["t0_before"]["auc"] - 0.015, "Catastrophic forgetting detected on T0!"
        assert res["tnew_after"]["f1"] >= res["tnew_before"]["f1"], "T1 performance did not improve/maintain!"
        assert res["tnew_after"]["auc"] >= 0.90

        # Verify version history & rollback works cleanly
        vers = lake_cl.list_versions()
        assert len(vers) == 1 and vers[0]["promoted"] == 1
        rb = lake_cl.rollback_version(model, vers[0]["version_id"], device="cpu")
        assert rb["rolled_back_to"] == vers[0]["version_id"]
