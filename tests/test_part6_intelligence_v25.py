"""Part 6: Deep Intelligence Verification Suite (NAM-PM v2.5).

Tests every core intelligence upgrade beyond static rules and naive auto-retraining:
  1. Zero-Shot Open-Vocabulary Brand Reasoning (unseen brands, asymmetric known-vs-unknown,
     accessory-target brand isolation, typo tolerance) + Combo/Multi-Pack Quantity verification
     + Self-Growing Learned Brand Lexicon.
  2. Smart Information-Density Packaging OCR Trigger (long spam-heavy titles vs clean titles).
  3. DB-Level Human Feedback Protection (`teacher_pseudo` can never overwrite `human_feedback`).
  4. Instant 1-Shot Episodic Precedent Memory Recall (with strict SKU/alnum conflict isolation).
  5. Dynamic Learned Domain Prototypes (`effective_ood` drops as new domains are mastered).
  6. Diverse MMR Active Learning Queue + Diagnostic `why_uncertain` + Borderline-to-Queue Harvesting.
  7. True Diagonal Fisher EWC + Stratified Internal Holdout Promotion Gate (resists memorization).
  8. Smarter Clustering (3-channel blocking + extreme price-outlier guard), Concurrent Thread-Safety,
     and Optional `NAMPM_API_KEY` Public-Tunnel Protection.
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

import src.web_app as web_app_mod
from src.attribute_verifier import verify_sku_consistency
from src.cluster_engine import run_multimodal_clustering
from src.config import EMBED_DIM
from src.continual_learning import (
    LiveDataLake,
    apply_precedent_memory,
    compute_effective_ood,
    pack_pair_feature_dict,
)
from src.cross_reranker import compute_lexical_alignment_features
from src.models import NAMPMv2
from src.noise_engine import make_missing_image
from src.packaging_ocr import should_run_ocr


class _BorderlineRerankerStub:
    """Deterministic reranker stub that returns exact lexical+middle scores to exercise borderline routing."""

    def score_pairs(self, pairs, batch_size=32, symmetric=True):
        out = []
        for a, b in pairs:
            lf = compute_lexical_alignment_features(a, b)
            ce_p = min(0.95, max(0.05, 0.20 + 0.80 * lf["lexical_score"]))
            comb = 0.55 * ce_p + 0.45 * lf["lexical_score"]
            out.append({"ce_logit": 0.0, "ce_prob": ce_p, "combined_text_prob": comb, **lf})
        return out


def test_zeroshot_unseen_brands_accessory_scope_combo_packs_and_learned_lexicon():
    # 1. Unseen / niche brands outside static 80-brand registry
    unseen_brand_conflicts = [
        ("Son dưỡng môi Blistex Medex 7g", "Son dưỡng môi Burt's Bees Beeswax 7g"),
        ("Sữa rửa mặt SVR Sebiaclear Gel Moussant 400ml", "Sữa rửa mặt Isis Pharma Teen Derm Gel 400ml"),
        ("Nước hoa hồng Klairs Supple Preparation 180ml", "Nước hoa hồng Caryophy Portulaca Toner 180ml"),
        ("Ốp lưng Spigen Ultra Hybrid cho iPhone 15 Pro", "Ốp lưng Nillkin CamShield cho iPhone 15 Pro"),
        ("Bàn phím cơ Aula F75 Mạch Xuôi", "Bàn phím cơ MonsGeek M1W Aluminum"),
        ("Tai nghe chụp tai Sennheiser Momentum 4", "Tai nghe chụp tai Edifier WH950NB"),
    ]
    for ta, tb in unseen_brand_conflicts:
        aud = verify_sku_consistency(ta, tb)
        assert aud["has_conflict"], f"Failed zero-shot brand conflict: {ta} vs {tb} -> {aud}"

    # 2. Positive unseen brand & typo resilience MUST NOT falsely conflict
    safe_positives = [
        ("Viên uống dầu cá Blackmores Odourless Fish Oil 1000mg lọ 200 viên", "Dầu cá không mùi Blackmores Fish Oil 1000mg hộp 200 viên Úc"),
        ("Son dưỡng môi Blistex Medex 7g", "Son duong moi Blistexx Medex 7g chinh hang"),
        ("Máy tính khoa học Casio FX-580VN X chính hãng", "Casio FX580VNX máy tính học sinh cấp 3 chính hãng"),
        ("Combo 2 chai Sữa rửa mặt CeraVe 473ml", "Cặp 2 chai Sữa rửa mặt CeraVe 473ml chính hãng"),
    ]
    for ta, tb in safe_positives:
        aud = verify_sku_consistency(ta, tb)
        assert not aud["has_conflict"], f"False conflict on safe positive: {ta} vs {tb} -> {aud['conflicts']}"

    # 3. Combo / Multi-pack vs Single Unit MUST conflict
    combo_conflicts = [
        ("Combo 2 chai Sữa rửa mặt CeraVe 473ml", "Sữa rửa mặt CeraVe 473ml chính hãng"),
        ("Sữa rửa mặt CeraVe 473ml x2", "Sữa rửa mặt CeraVe 473ml"),
        ("Set 3 hộp Kem dưỡng ẩm Cetaphil 550g", "Kem dưỡng ẩm Cetaphil 550g chính hãng"),
    ]
    for ta, tb in combo_conflicts:
        aud = verify_sku_consistency(ta, tb)
        assert aud["has_conflict"], f"Failed combo-vs-single conflict: {ta} vs {tb}"
        assert any("combo" in c["code"] for c in aud["conflicts"])

    # 4. Self-growing learned brand discovery in LiveDataLake
    with tempfile.TemporaryDirectory() as td:
        lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        v = np.ones(EMBED_DIM, dtype=np.float32)
        v /= np.linalg.norm(v)
        for idx, title in enumerate([
            "Sữa rửa mặt Caryophy Portulaca 150ml",
            "Nước hoa hồng Caryophy Portulaca Toner 300ml",
            "Serum trị mụn Caryophy Portulaca 10ml",
        ]):
            lake.ingest_item(f"it_{idx}", title, v, v, np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32))
        discovered = lake.discover_emerging_brands(min_freq=2)
        assert "caryophy" in discovered, f"Expected emerging brand 'caryophy' discovered, got {discovered}"


def test_smart_information_density_ocr_trigger():
    # Long spam-heavy Shopee title with zero brand/model/spec MUST trigger OCR!
    spam_long = "[FREESHIP HOÀN XU] Sữa rửa mặt chính hãng giá rẻ siêu tốt cho mọi loại da giao nhanh toàn quốc"
    assert len(spam_long) > 60
    assert should_run_ocr(spam_long, img_missing=False) is True
    # Short/missing titles trigger OCR
    assert should_run_ocr("Tai nghe Sony", img_missing=False) is True
    assert should_run_ocr("", img_missing=False) is True
    # Missing image NEVER triggers OCR
    assert should_run_ocr("", img_missing=True) is False
    # Clean informative title with brand + volume/model skips OCR cleanly
    assert should_run_ocr("Sữa rửa mặt CeraVe Foaming Cleanser 473ml cho da dầu", img_missing=False) is False
    assert should_run_ocr("Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB", img_missing=False) is False


def test_db_invariant_episodic_memory_dynamic_prototypes_and_mmr_queue():
    with tempfile.TemporaryDirectory() as td:
        lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        rng = np.random.default_rng(101)

        def _uvec(base, noise=0.0):
            x = base + noise * rng.normal(size=EMBED_DIM).astype(np.float32)
            return (x / (np.linalg.norm(x) + 1e-8)).astype(np.float32)

        # 1. DB Invariant: teacher_pseudo can NEVER overwrite human_feedback
        b1 = _uvec(rng.normal(size=EMBED_DIM).astype(np.float32))
        b2 = _uvec(b1, 0.04)
        blob = pack_pair_feature_dict(
            b1, b2, b1, b2,
            np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32),
            np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32),
            np.array([0.8, 0.6, 0.7, 0.7, 0.8, 0.0], dtype=np.float32),
        )
        lake.submit_feedback(
            "Bàn phím cơ Aula F75 Mạch Xuôi",
            "AULA F75 Custom Reaper Switch Bluetooth",
            label=1, feat_blob=blob, source="human_feedback", domain="keyboard",
        )
        attempt = lake.submit_feedback(
            "Bàn phím cơ Aula F75 Mạch Xuôi",
            "AULA F75 Custom Reaper Switch Bluetooth",
            label=0, feat_blob=blob, source="teacher_pseudo", domain="live_scan",
        )
        assert attempt.get("preserved_human") is True
        assert attempt["label"] == 1 and attempt["source"] == "human_feedback"

        # 2. Instant 1-Shot Episodic Precedent Recall (near-identical query matches; different model F87 does NOT!)
        prec_hit = lake.recall_precedent(
            _uvec(b1, 0.02), _uvec(b2, 0.02),
            "Bàn phím cơ Aula F75 Mạch Xuôi chính hãng",
            "[FREESHIP] AULA F75 Custom Reaper Switch Bluetooth",
        )
        assert prec_hit["matched"] is True and prec_hit["label"] == 1
        boosted = apply_precedent_memory(0.42, prec_hit, has_sku_conflict=False)
        assert boosted >= 0.78, f"Expected 1-shot precedent boost >= 0.78, got {boosted}"

        prec_miss_model = lake.recall_precedent(
            _uvec(b1, 0.02), _uvec(b2, 0.02),
            "Bàn phím cơ Aula F87 Mạch Xuôi chính hãng",
            "AULA F87 Custom Reaper Switch Bluetooth",
        )
        assert prec_miss_model["matched"] is False, f"Different model F87 falsely triggered F75 precedent: {prec_miss_model}"

        # 3. Dynamic Learned Domain Prototypes reduce effective_ood while keeping t0_ood transparent
        t0_proto = np.zeros((10, EMBED_DIM), dtype=np.float32)
        t0_proto[:, :32] = 1.0
        t0_proto /= np.linalg.norm(t0_proto, axis=-1, keepdims=True)

        new_domain_vec = np.zeros(EMBED_DIM, dtype=np.float32)
        new_domain_vec[128:160] = 1.0
        new_domain_vec /= np.linalg.norm(new_domain_vec)

        ood_before = compute_effective_ood(new_domain_vec, new_domain_vec, t0_proto, t0_proto, None, None)
        assert ood_before["effective_ood"] >= 0.65 and ood_before["domain_mastered"] is False

        lake.ingest_item("dom_1", "Bàn phím cơ Aula F75", new_domain_vec, new_domain_vec, np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32))
        lp_img, lp_txt = lake.get_learned_prototypes()
        ood_after = compute_effective_ood(new_domain_vec, new_domain_vec, t0_proto, t0_proto, lp_img, lp_txt)
        assert ood_after["t0_ood"] >= 0.65
        assert ood_after["effective_ood"] < 0.25 and ood_after["domain_mastered"] is True

        # 4. Diverse MMR Active Learning Queue (spreads out redundant iPhone spam to surface Laptop & Coffee!)
        for k in range(8):
            lake.log_uncertain_pair(
                f"Điện thoại Apple iPhone 15 128GB Chính Hãng bản {k}",
                f"iPhone 15 128GB VN/A nguyên seal shop {k}",
                feat_blob=blob, pred_prob=0.50, uncertainty=0.92, ood_score=0.60, disagreement=0.10, domain="phone",
            )
        lake.log_uncertain_pair(
            "Laptop Asus Vivobook 15 X1504ZA 16GB 512GB",
            "Máy tính xách tay VivoBook 15 16GB",
            feat_blob=blob, pred_prob=0.49, uncertainty=0.86, ood_score=0.72, disagreement=0.48, domain="laptop",
        )
        lake.log_uncertain_pair(
            "Cà phê hạt Arabica Cầu Đất 500g",
            "Cà phê rang mộc Đà Lạt 500gr",
            feat_blob=blob, pred_prob=0.51, uncertainty=0.84, ood_score=0.68, disagreement=0.20, domain="coffee",
        )
        top3 = lake.get_active_learning_queue(limit=3)
        domains_top3 = {item["domain"] for item in top3}
        assert len(domains_top3) == 3, f"Expected MMR queue to surface all 3 diverse domains, got {[x['domain'] for x in top3]}"
        assert all(bool(item.get("why_uncertain")) for item in top3)


def test_borderline_harvesting_diagonal_ewc_and_internal_holdout_gate():
    with tempfile.TemporaryDirectory() as td:
        lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        rng = np.random.default_rng(77)

        # 1. Verify borderline pairs route to uncertain_queue instead of being dropped
        base = rng.normal(size=EMBED_DIM).astype(np.float32)
        base /= np.linalg.norm(base)
        items = [
            {"title": "Tai nghe chụp tai Sony chống ồn không dây", "e_img": base, "e_txt": base, "ood_score": 0.65},
            {"title": "Tai nghe Sony Bluetooth bản mới chính hãng", "e_img": base, "e_txt": base, "ood_score": 0.65},
        ]
        harv = lake.harvest_weak_pairs(items, _BorderlineRerankerStub(), domain="borderline_test")
        assert harv["queued_uncertain"] >= 1, f"Expected borderline pair routed to Active Learning queue, got {harv}"

        # 2. Verify Diagonal Fisher EWC + Stratified Internal Holdout Gate (eval_holdout_new=None, n>=16)
        torch.manual_seed(7)
        scalers = {
            "img_mean": np.zeros(6, dtype=np.float32), "img_scale": np.ones(6, dtype=np.float32),
            "txt_mean": np.zeros(6, dtype=np.float32), "txt_scale": np.ones(6, dtype=np.float32),
        }

        def _mk(n, shift):
            ei1, ei2, et1, et2, qi1, qi2, qt1, qt2, cf, y = [], [], [], [], [], [], [], [], [], []
            for i in range(n):
                lbl = 1.0 if i % 2 == 0 else 0.0
                v = rng.normal(size=EMBED_DIM).astype(np.float32) + shift
                v /= np.linalg.norm(v) + 1e-8
                if lbl > 0.5:
                    v2 = v + 0.25 * rng.normal(size=EMBED_DIM).astype(np.float32)
                    c = np.array([0.85, 0.70, 0.80, 0.78, 0.90, 0.02], dtype=np.float32)
                else:
                    v2 = rng.normal(size=EMBED_DIM).astype(np.float32) + shift
                    c = np.array([0.18, 0.18, 0.25, 0.22, 0.15, 0.75], dtype=np.float32)
                v2 /= np.linalg.norm(v2) + 1e-8
                ei1.append(v); ei2.append(v2); et1.append(v); et2.append(v2)
                qi1.append(np.zeros(6, dtype=np.float32)); qi2.append(np.zeros(6, dtype=np.float32))
                qt1.append(np.zeros(6, dtype=np.float32)); qt2.append(np.zeros(6, dtype=np.float32))
                cf.append(c); y.append(lbl)
            return {
                "e_i1": np.stack(ei1), "e_i2": np.stack(ei2),
                "e_t1": np.stack(et1), "e_t2": np.stack(et2),
                "q_i1": np.stack(qi1), "q_i2": np.stack(qi2),
                "q_t1": np.stack(qt1), "q_t2": np.stack(qt2),
                "cf": np.stack(cf), "y": np.array(y, dtype=np.float32),
            }

        s0 = np.zeros(EMBED_DIM, dtype=np.float32); s0[:48] = 1.5
        s1 = np.zeros(EMBED_DIM, dtype=np.float32); s1[48:96] = 1.5
        t0_rep = _mk(160, s0)
        t0_hold = _mk(80, s0)
        t1_data = _mk(24, s1)
        replay_dict = {
            **{f"rep_{k}": v for k, v in t0_rep.items()},
            **{f"hold_{k}": v for k, v in t0_hold.items()},
        }

        model = NAMPMv2(EMBED_DIM, 6, bottleneck=32, hidden_dim=32, dropout=0.15)
        lake2 = LiveDataLake(lake_dir=Path(td) / "lake_ewc", versions_dir=Path(td) / "vers_ewc")
        for i in range(len(t1_data["y"])):
            b = pack_pair_feature_dict(
                t1_data["e_i1"][i], t1_data["e_i2"][i], t1_data["e_t1"][i], t1_data["e_t2"][i],
                t1_data["q_i1"][i], t1_data["q_i2"][i], t1_data["q_t1"][i], t1_data["q_t2"][i],
                t1_data["cf"][i],
            )
            src = "human_feedback" if i < 12 else "teacher_pseudo"
            lake2.submit_feedback(f"A_{i}", f"B_{i}", int(t1_data["y"][i]), feat_blob=b, source=src)

        res = lake2.run_incremental_update(
            model=model, scalers=scalers, replay_dict=replay_dict, device="cpu", epochs=12, lr=1.5e-3,
        )
        assert res["used_internal_holdout"] is True, f"Expected internal stratified holdout, got {res}"
        assert res["used_diagonal_fisher_ewc"] is True
        assert res["updated"] is True
        assert res["t0_after"]["auc"] >= res["t0_before"]["auc"] - 0.015


def test_clustering_price_outlier_thread_safety_and_optional_api_key():
    eng = web_app_mod.get_engine()
    orig_lake = eng.lake
    orig_clips = list(eng.clips)
    with tempfile.TemporaryDirectory() as td:
        eng.lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        try:
            # 1. Extreme price-outlier protection vs legitimate 12% shop discount
            blank = make_missing_image((224, 224))
            records = [
                {
                    "id": "r1", "gt_cluster": None,
                    "title": "Tai nghe Bluetooth không dây chống ồn Apple AirPods Pro 2 USB-C Chính Hãng",
                    "pil_img": blank, "image_url": "", "price_num": 5590000, "price_raw": "5.590.000₫",
                    "source": "Shopee Mall", "page_url": "", "variants": [], "noise_tag": "Sạch",
                },
                {
                    "id": "r2", "gt_cluster": None,
                    "title": "[FREESHIP] Apple AirPods Pro 2 USB-C tai nghe Bluetooth chống ồn chính hãng VN/A",
                    "pil_img": blank, "image_url": "", "price_num": 4990000, "price_raw": "4.990.000₫",
                    "source": "LazMall", "page_url": "", "variants": [], "noise_tag": "Sạch",
                },
                {
                    "id": "r3", "gt_cluster": None,
                    "title": "Tai nghe không dây AirPods Pro 2 siêu rẻ giá sỉ bảo hành 1 tháng",
                    "pil_img": blank, "image_url": "", "price_num": 49000, "price_raw": "49.000₫",
                    "source": "Shop Lạ", "page_url": "", "variants": [], "noise_tag": "Sạch",
                },
            ]
            cl = run_multimodal_clustering(eng, records)
            # Authentic r1 & r2 (11% price spread) MUST merge; 49k outlier r3 MUST stay out or flagged!
            merged_ids = [set(it["id"] for it in c["items"]) for c in cl["clusters"]]
            assert any({"r1", "r2"}.issubset(s) for s in merged_ids), f"Authentic AirPods pair failed to merge: {merged_ids}"
            assert not any("r3" in s and "r1" in s for s in merged_ids), f"49k outlier falsely merged with 5.59M retail AirPods: {cl}"

            # 2. Thread-safety check: concurrent search_catalog + catalog append must NEVER raise shape mismatch!
            errors = []

            def _search_worker(i: int):
                try:
                    eng.search_catalog(blank, f"Laptop Asus Vivobook 15 X1504ZA {i}", top_k=3)
                except Exception as exc:
                    errors.append(exc)

            def _append_worker(i: int):
                try:
                    v = np.zeros(EMBED_DIM, dtype=np.float32)
                    eng._append_catalog_vector(
                        {"id": f"thr_{i}", "title": f"Thread Test Item {i}", "category": "live_ingested",
                         "category_label": "Test", "image_url": "", "source": "Test"},
                        v, v, np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32),
                    )
                except Exception as exc:
                    errors.append(exc)

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_search_worker, k) for k in range(4)] + [pool.submit(_append_worker, k) for k in range(4)]
                for f in futs:
                    f.result()
            assert not errors, f"Concurrency errors detected: {errors}"
            # Trim our synthetic thread-test entries so catalog stays clean
            with eng._catalog_lock:
                keep_n = sum(1 for it in eng.catalog_items if not str(it.get("id", "")).startswith("thr_"))
                eng.catalog_items = eng.catalog_items[:keep_n]
                eng.cat_e_img = eng.cat_e_img[:keep_n]
                eng.cat_e_txt = eng.cat_e_txt[:keep_n]
                eng.cat_q_img = eng.cat_q_img[:keep_n]
                eng.cat_q_txt = eng.cat_q_txt[:keep_n]

            # 3. Optional NAMPM_API_KEY guard
            client = TestClient(web_app_mod.app)
            os.environ["NAMPM_API_KEY"] = "secret-nhom14-test"
            try:
                r_deny = client.post("/api/feedback", json={"label": 1, "title_a": "A", "title_b": "B"})
                assert r_deny.status_code == 401
                r_ok = client.post(
                    "/api/feedback",
                    headers={"X-API-Key": "secret-nhom14-test"},
                    json={"label": 1, "title_a": "Sản phẩm Test A", "title_b": "Sản phẩm Test B"},
                )
                assert r_ok.status_code == 200
                r_get = client.get("/api/learning/status")
                assert r_get.status_code == 200 and r_get.json()["api_key_protected"] is True
            finally:
                os.environ.pop("NAMPM_API_KEY", None)
        finally:
            eng.lake = orig_lake
            eng.clips = orig_clips


def test_security_hardening_ssrf_path_traversal_sqlite_cors_and_lossless_clips_merge():
    import json
    from src.cloud_sync import _merge_clips_json_files
    from src.cluster_engine import parse_uploaded_table
    from src.web_app import _is_safe_public_url, _sanitize_http_url

    # 1. SSRF Defense: block loopback, cloud metadata, LAN private IPs, IPv6 loopback, non-http schemes
    unsafe_urls = [
        "http://127.0.0.1:8000/api/health",
        "http://localhost:8000/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/router",
        "http://[::1]:8000/",
        "file:///C:/Windows/System32/drivers/etc/hosts",
        "javascript:alert(1)",
    ]
    for bad in unsafe_urls:
        assert _is_safe_public_url(bad) is False, f"SSRF guard failed to block unsafe URL: {bad}"

    # 2. XSS URL Sanitization
    assert _sanitize_http_url("javascript:alert(1)") == ""
    assert _sanitize_http_url("data:text/html,<script>alert(1)</script>") == ""
    assert _sanitize_http_url("https://shopee.vn/item-123") == "https://shopee.vn/item-123"

    # 3. Path Traversal Defense in CSV upload (must NOT read arbitrary local image files!)
    with tempfile.TemporaryDirectory() as td:
        secret_img = Path(td) / "secret_local.png"
        make_missing_image((64, 64)).save(secret_img, format="PNG")
        csv_bytes = (
            f"title,image_path,price\n"
            f"San pham A,{secret_img},100000\n"
            f"San pham B,/catalog-img/../../secret_local.png,120000\n"
        ).encode("utf-8")
        recs = parse_uploaded_table(csv_bytes, "attack.csv", None)
        assert len(recs) == 2
        assert recs[0]["noise_tag"] != "Sạch", "Arbitrary host image file was read via CSV path traversal!"
        assert recs[1]["noise_tag"] != "Sạch", "Directory traversal via /catalog-img/.. was not blocked!"

        # 4. Lossless clips.json merge preserves both local & remote clips
        loc_clips = Path(td) / "local_clips.json"
        rem_clips = Path(td) / "remote_clips.json"
        loc_clips.write_text(json.dumps([{"id": "c1", "title": "Local SP", "page_url": "https://shopee.vn/1"}]), encoding="utf-8")
        rem_clips.write_text(json.dumps([
            {"id": "c1", "title": "Local SP", "page_url": "https://shopee.vn/1"},
            {"id": "c2", "title": "Remote SP", "page_url": "https://lazada.vn/2"},
        ]), encoding="utf-8")
        added = _merge_clips_json_files(loc_clips, rem_clips)
        assert added == 1
        merged = json.loads(loc_clips.read_text(encoding="utf-8"))
        assert {c["id"] for c in merged} == {"c1", "c2"}

    # 5. Malformed SQLite rejection + Security Headers + Scoped CORS + Team server_config preserved
    client = TestClient(web_app_mod.app)
    r_bad_db = client.post(
        "/api/learning/import-bundle",
        files={"file": ("fake.db", b"NOT_A_SQLITE_FILE_PAYLOAD" * 10, "application/octet-stream")},
        data={"auto_train": "false"},
    )
    assert r_bad_db.status_code == 400

    r_ok = client.get("/api/health", headers={"Origin": "https://shopee.vn"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("x-content-type-options") == "nosniff"
    assert r_ok.headers.get("access-control-allow-origin") == "https://shopee.vn"

    r_evil = client.get("/api/health", headers={"Origin": "https://evil-attacker.example"})
    assert r_evil.status_code == 200
    assert r_evil.headers.get("access-control-allow-origin") is None

    # Verify team's cloud/discovery destination was NOT altered
    srv_cfg = json.loads((Path(__file__).resolve().parent.parent / "chrome_extension" / "server_config.json").read_text(encoding="utf-8"))
    assert "ale914065-stack/nhom14" in srv_cfg.get("discoveryUrl", "")

