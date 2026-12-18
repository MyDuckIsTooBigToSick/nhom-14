"""Final Whole-Project End-to-End Integration & OOD Stress Test Suite (NAM-PM v2 Assembled Workbench).

Verifies all 5 upgraded parts working together inside the live FastAPI Workbench:
  1. Engine boot, VRAM budget (< 4GB RTX 3050), health & UI serving.
  2. In-domain noisy catalog search (banner, crop, spam, truncate, missing) + Out-of-T0 OOD rejection.
  3. 1-vs-1 Compare on unseen OOD paraphrases, hard siblings, accessories, and Packaging OCR visual rescue.
  4. Batch Graph Clustering on noisy Lazada VN benchmark + brand-new Unseen-Domain OOD CSV upload.
  5. Complete Continual Learning Loop: Live ingestion -> Autonomous Harvesting -> Human Feedback ->
     Continual Incremental Update (Experience Replay + Regression Gate) -> Live Improvement -> Rollback.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

import src.web_app as web_app_mod
from src.config import RESULTS_DIR
from src.continual_learning import LiveDataLake
from src.ood_benchmark import make_packaging_card


def _pil_to_png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def e2e_client():
    """Boot the assembled FastAPI app with an isolated temporary LiveDataLake so tests stay clean & repeatable."""
    with tempfile.TemporaryDirectory() as td:
        eng = web_app_mod.get_engine()
        orig_lake = eng.lake
        orig_clips = list(eng.clips)
        eng.lake = LiveDataLake(lake_dir=Path(td) / "lake", versions_dir=Path(td) / "vers")
        client = TestClient(web_app_mod.app)
        yield client, eng
        # Restore clean production state & base model weights after E2E suite
        try:
            client.post("/api/learning/rollback", json={"version_id": "base"})
        except Exception:
            pass
        eng.lake = orig_lake
        eng.clips = orig_clips


def test_e2e_health_ui_and_vram_budget(e2e_client):
    client, _ = e2e_client
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Học liên tục (v2)" in r_home.text

    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ready"
    assert data["use_v2"] is True
    assert data["cross_encoder_active"] is True
    assert data["ocr_active"] is True
    assert data["catalog_size"] >= 1400

    vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0
    print(f"\n[E2E Health] device={data['device']}, version={data['model_version']}, catalog={data['catalog_size']}, peak_vram_gb={vram_gb}")
    if torch.cuda.is_available():
        assert vram_gb < 3.6, f"VRAM usage {vram_gb}GB dangerously close to 4GB RTX 3050 limit!"


def test_e2e_search_in_domain_noise_and_ood_rejection(e2e_client):
    client, eng = e2e_client
    sample = next((it for it in eng.catalog_items if "shd6011" in it["title"].lower()), eng.catalog_items[0])

    # 1. Noisy cross-angle search (banner + spam, and fixed crop + truncate!)
    for im_n, tx_n in [("banner", "spam"), ("crop", "truncate"), ("missing", "clean")]:
        res = client.post(
            "/api/search",
            data={"sample_id": sample["id"], "img_noise": im_n, "txt_noise": tx_n, "top_k": "5"},
        )
        assert res.status_code == 200
        d = res.json()
        top1 = d["results"][0]
        # Accept either the exact listing ID or another real Lazada seller's listing of the exact same SHD6011 SKU!
        assert (
            top1["id"] == sample["id"] or "shd6011" in top1["title"].lower()
        ), f"Noise ({im_n},{tx_n}) missed Top-1 SHD6011: got {top1['title']}"
        assert top1["is_match"] is True, f"Noise ({im_n},{tx_n}) scored too low: {top1['nampm_prob']}"

    # 2. Completely Out-of-T0 query (RTX 4070 GPU) -> must NOT falsely match Lazada items!
    res_ood = client.post(
        "/api/search",
        data={"title": "Card màn hình ASUS Dual GeForce RTX 4070 OC 12GB GDDR6X", "top_k": "5"},
    )
    assert res_ood.status_code == 200
    d_ood = res_ood.json()
    assert d_ood["results"][0]["is_match"] is False, f"OOD GPU falsely matched Lazada catalog: {d_ood['results'][0]}"


def test_e2e_compare_ood_paraphrase_siblings_and_ocr_rescue(e2e_client):
    client, _ = e2e_client

    # 1. Unseen OOD Cross-Seller Paraphrase -> MATCH
    r_pos = client.post(
        "/api/compare",
        data={
            "title_a": "Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB SSD 15.6 inch FHD",
            "title_b": "[CHÍNH HÃNG] Máy tính xách tay ASUS VivoBook 15 X1504ZA Core i5 1235U RAM 16GB ổ cứng 512GB màn 15.6 FHD",
        },
    )
    assert r_pos.status_code == 200
    dp = r_pos.json()
    assert dp["nampm"]["is_match"] is True, f"OOD Laptop paraphrase failed: {dp['nampm']}"
    assert dp["sku_audit"]["has_conflict"] is False
    assert dp["pair_token"].startswith("pt_")

    # 2. Unseen OOD Hard Siblings & Accessory -> REJECT
    hard_negs = [
        ("Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB", "Laptop Asus Vivobook 15 X1504ZA i5-1235U 8GB 512GB"),
        ("Điện thoại Apple iPhone 15 128GB Chính Hãng VN/A", "Điện thoại Apple iPhone 15 Pro 128GB Chính Hãng VN/A"),
        ("Máy in laser trắng đen Canon LBP 2900", "Hộp mực in 12A dùng cho máy in Canon LBP 2900 HP 1020"),
        ("Cà phê hạt Arabica Cầu Đất Đà Lạt gói 500g", "Cà phê hạt Arabica Cầu Đất Đà Lạt gói 1kg"),
    ]
    for ta, tb in hard_negs:
        r_neg = client.post("/api/compare", data={"title_a": ta, "title_b": tb})
        assert r_neg.status_code == 200
        dn = r_neg.json()
        assert dn["nampm"]["is_match"] is False, f"OOD hard neg falsely matched: {ta} vs {tb} -> {dn['nampm']}"
        assert dn["sku_audit"]["has_conflict"] is True

    # 3. Packaging OCR Visual Conflict Catch (vague titles, box says WH-1000XM5 vs WH-1000XM4!)
    box_xm5 = _pil_to_png_bytes(make_packaging_card("SONY", "WH-1000XM5", "30H ANC"))
    box_xm4 = _pil_to_png_bytes(make_packaging_card("SONY", "WH-1000XM4", "30H ANC"))
    r_ocr_neg = client.post(
        "/api/compare",
        data={"title_a": "Tai nghe Sony", "title_b": "Tai nghe Sony"},
        files={"file_a": ("xm5.png", box_xm5, "image/png"), "file_b": ("xm4.png", box_xm4, "image/png")},
    )
    assert r_ocr_neg.status_code == 200
    do_neg = r_ocr_neg.json()
    assert do_neg["sku_audit"]["has_conflict"] is True, f"OCR failed to detect XM5 vs XM4: {do_neg}"
    assert do_neg["nampm"]["is_match"] is False

    # 4. Packaging OCR Missing-Title Visual Rescue (title_b is completely empty, image has promo banner!)
    box_xm5_banner = _pil_to_png_bytes(make_packaging_card("SONY", "WH-1000XM5", "30H ANC", add_promo_overlay=True))
    r_ocr_pos = client.post(
        "/api/compare",
        data={"title_a": "Tai nghe chống ồn Sony WH-1000XM5 chính hãng", "title_b": ""},
        files={"file_a": ("xm5a.png", box_xm5, "image/png"), "file_b": ("xm5b.png", box_xm5_banner, "image/png")},
    )
    assert r_ocr_pos.status_code == 200
    do_pos = r_ocr_pos.json()
    assert "sony" in do_pos["processed_b"]["ocr_text"].lower()
    assert do_pos["nampm"]["is_match"] is True, f"OCR failed to rescue missing-title match: {do_pos['nampm']}"


def test_e2e_clustering_benchmark_and_unseen_ood_csv(e2e_client):
    client, _ = e2e_client

    # 1. Noisy multi-marketplace benchmark (33 listings with banner/spam/missing/blur)
    r_b = client.post("/api/cluster/benchmark", data={"num_products": "12", "noisy_mode": "true", "seed": "42"})
    assert r_b.status_code == 200
    db = r_b.json()
    nam_m = db["metrics"]["nampm"]
    nv_m = db["metrics"]["naive"]
    print(f"\n[E2E Cluster Benchmark (33 noisy VN)] NAM-PM v2: {nam_m} | Naive: {nv_m}")
    assert nam_m["pairwise_f1"] >= 0.92, f"Expected cluster F1 >= 0.92, got {nam_m}"
    assert nam_m["pairwise_f1"] > nv_m["pairwise_f1"]

    # 2. Brand-new Unseen Out-of-T0 Domain CSV Upload (zero Lazada T0 products!)
    ood_csv = "\n".join(
        [
            "group_id,title,price,source",
            'LAP16,"Laptop Asus Vivobook 15 X1504ZA i5-1235U 16GB 512GB SSD",13990000,Shopee Mall',
            'LAP16,"[CHÍNH HÃNG] Máy tính xách tay ASUS VivoBook 15 X1504ZA Core i5 1235U RAM 16GB ổ cứng 512GB",13450000,LazMall',
            'LAP8,"Laptop Asus Vivobook 15 X1504ZA i5-1235U 8GB 512GB SSD",11990000,Tiki Trading',
            'COF500,"Cà phê hạt rang mộc Arabica Cầu Đất Đà Lạt gói 500g nguyên chất",185000,Shopee',
            'COF500,"[MỚI RANG] Hạt cà phê Arabica Cầu Đất 500gr rang mộc 100% Đà Lạt",169000,Lazada',
            'COF1000,"Cà phê hạt Arabica Cầu Đất Đà Lạt gói 1kg nguyên chất",340000,Shopee',
            'PRT,"Máy in laser trắng đen Canon LBP 2900 chính hãng",3890000,Tiki',
            'PRT,"[MALL] Canon LBP2900 máy in văn phòng laser đơn sắc mới 100%",3650000,Shopee Mall',
            'TONER,"Hộp mực in 12A dùng cho máy in Canon LBP 2900 HP 1020",145000,Shopee',
            'IP15_128,"Điện thoại Apple iPhone 15 128GB VN/A Chính Hãng",18990000,Shopee Mall',
            'IP15_128,"[TRẢ GÓP 0%] iPhone 15 128GB Chính hãng VN/A nguyên seal",18490000,LazMall',
            'IP15_PRO,"Điện thoại Apple iPhone 15 Pro 128GB Chính Hãng VN/A",24990000,Shopee Mall',
        ]
    ).encode("utf-8-sig")

    r_csv = client.post(
        "/api/cluster/upload",
        files={"file": ("ood_unseen_test.csv", ood_csv, "text/csv")},
        data={"ingest_to_lake": "true"},
    )
    assert r_csv.status_code == 200
    dc = r_csv.json()
    m_ood_cl = dc["metrics"]["nampm"]
    m_ood_nv = dc["metrics"]["naive"]
    print(f"\n[E2E OOD Unseen CSV Clustering] NAM-PM v2: {m_ood_cl} | Naive: {m_ood_nv} | Harvested: {dc.get('harvest_detail')}")
    assert m_ood_cl["pairwise_f1"] >= 0.90, f"Expected OOD CSV clustering F1 >= 0.90, got {m_ood_cl}"
    assert m_ood_cl["ari"] >= 0.88, f"Expected OOD CSV ARI >= 0.88, got {m_ood_cl}"
    assert m_ood_cl["pairwise_f1"] > m_ood_nv["pairwise_f1"]

    # Export CSV endpoint works too
    r_exp = client.get("/api/cluster/export-csv")
    assert r_exp.status_code == 200 and len(r_exp.content) > 100


def test_e2e_continual_learning_loop_adapts_live_without_forgetting(e2e_client):
    client, _ = e2e_client

    # Measure BEFORE score on the 2 tricky OOD abbreviation pairs (Series 9 vs S9, FX-580VN X vs FX580VNX)
    tricky_pairs = [
        ("Đồng hồ thông minh Apple Watch Series 9 GPS 41mm Viền Nhôm", "Apple Watch S9 41mm GPS bản vỏ nhôm dây cao su chính hãng VN/A", 1),
        ("Máy tính khoa học Casio FX-580VN X chính hãng Bitex", "Casio FX580VNX máy tính học sinh cấp 3 chính hãng tem Bitex", 1),
        ("Apple Watch Series 9 GPS 41mm", "Apple Watch Series 9 GPS 45mm", 0),
        ("Casio FX-580VN X chính hãng", "Casio FX-880BTG chính hãng", 0),
        ("Tai nghe Sony WH-1000XM5 chính hãng", "Sony WH1000XM5 tai nghe chống ồn không dây", 1),
        ("Tai nghe Sony WH-1000XM5 chính hãng", "Tai nghe Sony WH-1000XM4 chính hãng", 0),
    ]
    before_scores = []
    for ta, tb, y in tricky_pairs:
        r = client.post("/api/compare", data={"title_a": ta, "title_b": tb})
        assert r.status_code == 200
        d = r.json()
        before_scores.append((ta, tb, y, d["nampm"]["prob"], d["pair_token"]))
        # Submit Human-in-the-Loop feedback for each pair!
        rf = client.post("/api/feedback", json={"pair_token": d["pair_token"], "label": y, "note": "E2E continual teaching"})
        assert rf.status_code == 200

    # Also trigger Autonomous Harvesting on items ingested into Live Lake from previous OOD CSV test
    rh = client.post("/api/learning/harvest", json={"domain": "ood_e2e", "max_pairs": 40})
    assert rh.status_code == 200

    # Run Continual Learning Update (T_new + T0 Experience Replay + EWC Anchor + Regression Gate)
    ru = client.post("/api/learning/update", json={"epochs": 14, "lr": 0.0008, "min_new_pairs": 4})
    assert ru.status_code == 200
    du = ru.json()
    print(f"\n[E2E Continual Update] {json.dumps(du, ensure_ascii=False)}")
    assert du["updated"] is True, f"Continual update rejected: {du}"
    assert du["t0_after"]["auc"] >= du["t0_before"]["auc"] - 0.015, "T0 catastrophic forgetting!"
    assert du["tnew_after"]["f1"] >= du["tnew_before"]["f1"]

    # Verify live model version updated & re-check tricky positive pairs!
    r_st = client.get("/api/learning/status").json()
    assert r_st["model_version"] == du["version_id"]

    after_pos_probs = []
    before_pos_probs = []
    for ta, tb, y, p_bef, _ in before_scores:
        d_aft = client.post("/api/compare", data={"title_a": ta, "title_b": tb}).json()
        if y == 1:
            before_pos_probs.append(p_bef)
            after_pos_probs.append(d_aft["nampm"]["prob"])

    print(f"[E2E Live Adaptation] Tricky OOD Positive Mean Prob: {sum(before_pos_probs)/len(before_pos_probs):.4f} -> {sum(after_pos_probs)/len(after_pos_probs):.4f}")
    assert sum(after_pos_probs) / len(after_pos_probs) > sum(before_pos_probs) / len(before_pos_probs), "Live model failed to improve on taught OOD cases!"

    # Save consolidated E2E verification report!
    e2e_summary = {
        "status": "PASSED",
        "continual_update": {
            "version_id": du["version_id"],
            "n_human_pairs": du["n_human_pairs"],
            "n_pseudo_pairs": du["n_pseudo_pairs"],
            "n_replay_pairs": du["n_replay_pairs"],
            "t0_auc_before": du["t0_before"]["auc"],
            "t0_auc_after": du["t0_after"]["auc"],
            "tnew_f1_before": du["tnew_before"]["f1"],
            "tnew_f1_after": du["tnew_after"]["f1"],
            "elapsed_sec": du["elapsed_sec"],
        },
        "live_adaptation_tricky_ood_pos_prob": {
            "before_mean": round(sum(before_pos_probs) / len(before_pos_probs), 4),
            "after_mean": round(sum(after_pos_probs) / len(after_pos_probs), 4),
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0,
    }
    (RESULTS_DIR / "whole_project_e2e_report.json").write_text(json.dumps(e2e_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify clean rollback to base v2
    rb = client.post("/api/learning/rollback", json={"version_id": "base"})
    assert rb.status_code == 200
    assert rb.json()["rolled_back_to"] == "M8_NAM_PM_v2"
