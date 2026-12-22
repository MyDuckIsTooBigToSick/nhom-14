"""Graph-Based Multimodal Product Clustering & Batch Deduplication Engine (NAM-PM).

Implements the real-world Entity Resolution / Catalog Deduplication pipeline used by
marketplaces (Shopee, Amazon Buy Box, Google Shopping) and price-intelligence tools:
  Stage 1 (Blocking):    Fast O(N*k) CLIP + centered mCLIP nearest-neighbor candidate generation
  Stage 2 (Scoring):     Batched GPU NAM-PM (QCA-Gate) & Naive Fusion pairwise matching
  Stage 3 (Clustering):  SKU-conflict pruning + transitive-safe average-linkage clustering
                         with automatic per-cluster price ranking (cheapest -> highest)
                         and optional ground-truth evaluation (Pairwise F1 & Adjusted Rand Index).
"""

from __future__ import annotations

import csv
import io
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import adjusted_rand_score

from src.attribute_verifier import apply_sku_calibration, verify_sku_consistency
from src.continual_learning import apply_precedent_memory
from src.cross_reranker import canonicalize_vn_title
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    make_missing_image,
)
from src.packaging_ocr import should_run_ocr


def parse_price_vnd(raw: Any) -> Optional[int]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, (int, np.integer)):
        return int(raw) if int(raw) > 0 else None
    if isinstance(raw, (float, np.floating)):
        return int(round(float(raw))) if float(raw) > 0 else None
    s = str(raw).strip()
    if not s:
        return None
    # Take first price in a range like "75.000₫ - 109.000₫"
    part = re.split(r"\s*[-–~]\s*", s)[0]
    digits = re.sub(r"[^\d]", "", part)
    if not digits:
        return None
    val = int(digits)
    return val if val > 0 else None


def format_price_vnd(val: Optional[int], fallback: str = "") -> str:
    if val is not None and val > 0:
        return f"{val:,}".replace(",", ".") + "₫"
    return (fallback or "").strip()


def _pairwise_clustering_metrics(gt_labels: List[str], pred_labels: List[int]) -> Dict[str, float]:
    """Compute exact Pairwise Precision, Recall, F1, and Adjusted Rand Index (ARI)."""
    n = len(gt_labels)
    if n < 2:
        return {"pairwise_precision": 1.0, "pairwise_recall": 1.0, "pairwise_f1": 1.0, "ari": 1.0}
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_gt = gt_labels[i] == gt_labels[j]
            same_pr = pred_labels[i] == pred_labels[j]
            if same_gt and same_pr:
                tp += 1
            elif (not same_gt) and same_pr:
                fp += 1
            elif same_gt and (not same_pr):
                fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    ari = float(adjusted_rand_score(gt_labels, pred_labels))
    return {
        "pairwise_precision": round(prec, 4),
        "pairwise_recall": round(rec, 4),
        "pairwise_f1": round(f1, 4),
        "ari": round(ari, 4),
    }


def _agglomerative_cluster(
    n: int,
    scored_edges: List[Tuple[int, int, float, bool]],
    threshold: float,
    txts: Optional[List[str]] = None,
    variants_list: Optional[List[List[str]]] = None,
    enforce_sku_check: bool = False,
    ocr_txts: Optional[List[str]] = None,
    learned_brands: Optional[set] = None,
    miss_img_mask: Optional[List[bool]] = None,
    miss_txt_mask: Optional[List[bool]] = None,
) -> List[int]:
    """Transitive-safe average-linkage clustering with hard-negative transitive veto.

    Merges two clusters only if:
      1. The connecting edge >= threshold,
      2. No cross-cluster pair has a hard SKU conflict OR confident neural veto (p < 0.12 on shared modality),
      3. Average cross-cluster support (counting unblocked distant pairs as 0.0) stays >= 0.72 * threshold.
    """
    edge_map: Dict[Tuple[int, int], Tuple[float, bool]] = {}
    for u, v, sc, conf in scored_edges:
        a, b = (u, v) if u < v else (v, u)
        edge_map[(a, b)] = (sc, conf)

    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    owner = list(range(n))

    valid_edges = [(sc, u, v) for (u, v, sc, conf) in scored_edges if (not conf) and sc >= threshold]
    valid_edges.sort(reverse=True)

    for sc, u, v in valid_edges:
        cu, cv = owner[u], owner[v]
        if cu == cv:
            continue
        members_u = clusters[cu]
        members_v = clusters[cv]

        conflict_found = False
        cross_scores: List[float] = []
        for a in members_u:
            for b in members_v:
                key = (a, b) if a < b else (b, a)
                if key in edge_map:
                    e_sc, e_conf = edge_map[key]
                    if e_conf:
                        conflict_found = True
                        break
                    # Shared-modality confident negative veto: prevents transitive chaining across two distinct products!
                    if enforce_sku_check and e_sc < 0.12:
                        shared_vis = (not miss_img_mask[a] and not miss_img_mask[b]) if miss_img_mask else True
                        shared_txt = (not miss_txt_mask[a] and not miss_txt_mask[b]) if miss_txt_mask else True
                        if shared_vis or shared_txt:
                            conflict_found = True
                            break
                    cross_scores.append(e_sc)
                else:
                    # Distant pair excluded by Stage 1 Blocking -> low support
                    cross_scores.append(0.0)
                if enforce_sku_check and txts is not None:
                    va = variants_list[a] if variants_list else None
                    vb = variants_list[b] if variants_list else None
                    oa = ocr_txts[a] if ocr_txts else ""
                    ob = ocr_txts[b] if ocr_txts else ""
                    if verify_sku_consistency(
                        txts[a], txts[b], variants_a=va, variants_b=vb,
                        ocr_a=oa, ocr_b=ob, learned_brands=learned_brands,
                    )["has_conflict"]:
                        conflict_found = True
                        break
            if conflict_found:
                break
        if conflict_found:
            continue
        if cross_scores and (sum(cross_scores) / len(cross_scores)) < threshold * 0.72:
            continue

        # Merge smaller into larger
        if len(members_u) < len(members_v):
            cu, cv = cv, cu
            members_u, members_v = members_v, members_u
        clusters[cu].extend(members_v)
        for m in members_v:
            owner[m] = cu
        del clusters[cv]

    # Normalize cluster IDs 0..K-1
    id_map: Dict[int, int] = {}
    labels = []
    for i in range(n):
        c = owner[i]
        if c not in id_map:
            id_map[c] = len(id_map)
        labels.append(id_map[c])
    return labels


@torch.inference_mode()
def run_multimodal_clustering(
    engine: Any,
    records: List[Dict[str, Any]],
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute 3-stage multimodal entity resolution & clustering over an arbitrary list of product listings."""
    t0 = time.perf_counter()
    n = len(records)
    if n == 0:
        return {
            "summary": {"total_items": 0, "total_clusters": 0, "duplicate_clusters": 0, "singleton_count": 0},
            "clusters": [],
            "singletons": [],
            "blocked_conflicts": [],
            "metrics": None,
            "rows_for_export": [],
        }

    # 1. Batch-encode images, text embeddings, and 12 quality cues
    # Keep missing titles genuinely flagged as missing in q_txt so QCA-Gate shifts weight to visuals!
    imgs = [r["pil_img"] for r in records]
    txts = [r["title"] for r in records]
    q_img = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
    ocr_txts = [""] * n
    if getattr(engine, "ocr", None) is not None and engine.ocr.available:
        for i in range(n):
            t_cur = (txts[i] or "").strip()
            # Keep empty-title items purely visual-gated in clustering so noisy background OCR doesn't distort Stage-3 verification
            if len(t_cur) > 0 and should_run_ocr(t_cur, img_missing=bool(q_img[i, 0] > 0.5)):
                ocr_txts[i] = engine.ocr.extract_text(imgs[i], filter_promo=True)["clean_text"]

    e_img = engine.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
    # Zero out missing-image embeddings so missing placeholders never produce fake visual similarity
    for i in range(n):
        if q_img[i, 0] > 0.5:
            e_img[i] = 0.0

    if engine.multi_txt is not None:
        e_txt_raw = np.zeros((n, e_img.shape[1]), dtype=np.float32)
        non_empty_idx = [i for i, t in enumerate(txts) if (t or "").strip()]
        if non_empty_idx:
            enc_t = engine.multi_txt.encode(
                [txts[i] for i in non_empty_idx],
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            e_txt_raw[non_empty_idx] = enc_t
        e_txt = e_txt_raw if getattr(engine, "use_v2", False) else engine._center_txt(e_txt_raw)
        e_txt_naive = engine._center_txt_naive(e_txt_raw) if hasattr(engine, "_center_txt_naive") else e_txt
    else:
        e_txt = engine.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
        e_txt_naive = e_txt

    q_txt = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)
    t_enc = (time.perf_counter() - t0) * 1000.0

    # 2. Stage 1 Blocking: 3-Channel Hybrid Top-K Neighbors (Visual + Dynamically-Centered Text + Fast Canonical Lexical Recall)
    t1 = time.perf_counter()
    sim_i = e_img @ e_img.T
    sim_t = e_txt @ e_txt.T
    if n > 2:
        valid_t_mask = np.linalg.norm(e_txt, axis=-1) > 1e-5
        if valid_t_mask.sum() > 2:
            mu_b = e_txt[valid_t_mask].mean(axis=0)
            e_txt_c = e_txt - mu_b
            norms_c = np.linalg.norm(e_txt_c, axis=-1, keepdims=True)
            e_txt_c = np.where(norms_c > 1e-8, e_txt_c / np.maximum(norms_c, 1e-8), 0.0)
            e_txt_c[~valid_t_mask] = 0.0
            sim_t_retr = e_txt_c @ e_txt_c.T
        else:
            sim_t_retr = sim_t.copy()
    else:
        sim_t_retr = sim_t.copy()

    # Fast canonical lexical recall matrix (<2ms for <=150 items): rescues SKU codes & spam-heavy VN titles!
    sim_lex = np.zeros((n, n), dtype=np.float32)
    tok_sets = [
        {t for t in canonicalize_vn_title(f"{txts[i]} {ocr_txts[i]}").split() if len(t) >= 2}
        for i in range(n)
    ]
    for i in range(n):
        ti = tok_sets[i]
        if not ti:
            continue
        for j in range(i + 1, n):
            tj = tok_sets[j]
            if not tj:
                continue
            inter = ti & tj
            if inter:
                sc_l = sum(2.5 if (any(ch.isdigit() for ch in w) and any(ch.isalpha() for ch in w)) else 1.0 for w in inter)
                val = sc_l / max(min(len(ti), len(tj)), 1)
                sim_lex[i, j] = sim_lex[j, i] = val

    np.fill_diagonal(sim_i, -2.0)
    np.fill_diagonal(sim_t, -2.0)
    np.fill_diagonal(sim_t_retr, -2.0)
    np.fill_diagonal(sim_lex, -2.0)

    k_block = min(14, max(1, n - 1))
    cand_pairs_set = set()
    for i in range(n):
        if q_img[i, 0] > 0.5:
            scores_i = 0.65 * sim_t_retr[i] + 0.35 * sim_lex[i]
        elif q_txt[i, 0] > 0.5:
            scores_i = sim_i[i]
        else:
            scores_i = 0.38 * sim_i[i] + 0.37 * sim_t_retr[i] + 0.25 * sim_lex[i]
        top_nbrs = np.argsort(-scores_i)[:k_block]
        # Also include top-3 pure visual, pure centered-text, and non-zero lexical neighbors so single-channel matches are never missed!
        top_vis = [int(j) for j in np.argsort(-sim_i[i])[:3] if q_img[i, 0] < 0.5 and sim_i[i, j] > 0.25]
        top_txt = [int(j) for j in np.argsort(-sim_t_retr[i])[:3] if q_txt[i, 0] < 0.5 and sim_t_retr[i, j] > 0.10]
        top_lex = [int(j) for j in np.argsort(-sim_lex[i])[:3] if q_txt[i, 0] < 0.5 and sim_lex[i, j] > 0.10]
        for j in set(top_nbrs.tolist()) | set(top_vis) | set(top_txt) | set(top_lex):
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            cand_pairs_set.add((a, b))
    cand_pairs = sorted(cand_pairs_set)
    t_block = (time.perf_counter() - t1) * 1000.0

    # 3. Stage 2 Batched GPU NAM-PM v2 (+ Cross-Encoder) & Naive Fusion scoring on all candidate edges
    t2 = time.perf_counter()
    M = len(cand_pairs)
    th_nam = float(threshold_override) if threshold_override is not None else max(0.48 if getattr(engine, "use_v2", False) else 0.60, float(engine.nampm_th))
    th_naive = max(0.60, float(engine.naive_th))

    nam_edges: List[Tuple[int, int, float, bool]] = []
    naive_edges: List[Tuple[int, int, float, bool]] = []
    edge_details: Dict[Tuple[int, int], Dict[str, Any]] = {}
    blocked_conflicts: List[Dict[str, Any]] = []

    if M > 0:
        u_idx = np.array([p[0] for p in cand_pairs], dtype=np.int64)
        v_idx = np.array([p[1] for p in cand_pairs], dtype=np.int64)

        # Compute Multilingual Cross-Encoder + lexical alignment features for all candidate edges when v2 is active
        cf_all = None
        if getattr(engine, "use_v2", False) and getattr(engine, "reranker", None) is not None:
            pair_text_list = [(txts[u], txts[v]) for u, v in cand_pairs]
            ce_dicts = engine.reranker.score_pairs(pair_text_list, batch_size=64, symmetric=True)
            cf_all = np.stack(
                [
                    np.array(
                        [
                            c["ce_prob"], c["tok_jaccard"], c["tok_containment"],
                            c["char_ngram_dice"], c["alnum_overlap"], c["alnum_conflict_ratio"],
                        ],
                        dtype=np.float32,
                    )
                    for c in ce_dicts
                ],
                axis=0,
            )

        p_nam_list, g_img_list, g_txt_list, g_cross_list, p_naive_list = [], [], [], [], []
        for s in range(0, M, 256):
            us, vs = u_idx[s : s + 256], v_idx[s : s + 256]
            ei1 = torch.from_numpy(e_img[us]).to(engine.device)
            ei2 = torch.from_numpy(e_img[vs]).to(engine.device)
            et1 = torch.from_numpy(e_txt[us]).to(engine.device)
            et2 = torch.from_numpy(e_txt[vs]).to(engine.device)
            qi1 = torch.from_numpy(engine._scale_q_img(q_img[us])).to(engine.device)
            qi2 = torch.from_numpy(engine._scale_q_img(q_img[vs])).to(engine.device)
            qt1 = torch.from_numpy(engine._scale_q_txt(q_txt[us])).to(engine.device)
            qt2 = torch.from_numpy(engine._scale_q_txt(q_txt[vs])).to(engine.device)

            if getattr(engine, "use_v2", False) and cf_all is not None:
                cf_t = torch.from_numpy(cf_all[s : s + 256]).to(engine.device)
                o_nam = engine.nampm_model(ei1, ei2, et1, et2, qi1, qi2, qt1, qt2, cf_t)
                p_nam_list.append(o_nam["prob"].cpu().numpy())
            else:
                o_nam = engine.nampm_model(ei1, ei2, et1, et2, qi1, qi2, qt1, qt2)
                p_nam_list.append(torch.sigmoid(o_nam["logit"]).cpu().numpy())
            g_img_list.append(o_nam["g_img"].cpu().numpy())
            g_txt_list.append(o_nam["g_txt"].cpu().numpy())
            g_cross_list.append(o_nam["g_cross"].cpu().numpy())

            et1_nv = torch.from_numpy(e_txt_naive[us]).to(engine.device)
            et2_nv = torch.from_numpy(e_txt_naive[vs]).to(engine.device)
            o_nv = engine.naive_model(ei1, ei2, et1_nv, et2_nv)
            p_naive_list.append(torch.sigmoid(o_nv["logit"]).cpu().numpy())

        p_nam_arr = np.concatenate(p_nam_list)
        g_img_arr = np.concatenate(g_img_list)
        g_txt_arr = np.concatenate(g_txt_list)
        g_cross_arr = np.concatenate(g_cross_list)
        p_naive_arr = np.concatenate(p_naive_list)

        # Stage 3 SKU Consistency, Episodic Memory & Extreme Price-Ratio Sanity Audit on candidate edges
        lake = getattr(engine, "lake", None)
        learned_brands = lake.discover_emerging_brands() if lake is not None else set()

        for idx, (u, v) in enumerate(cand_pairs):
            pn = float(p_nam_arr[idx])
            pv = float(p_naive_arr[idx])
            both_miss_img = bool(q_img[u, 0] > 0.5 and q_img[v, 0] > 0.5)
            both_miss_txt = bool(q_txt[u, 0] > 0.5 and q_txt[v, 0] > 0.5)
            ci = 0.0 if both_miss_img else float(sim_i[u, v])
            ct = 0.0 if both_miss_txt else float(sim_t[u, v])
            gi = float(g_img_arr[idx])
            gt = float(g_txt_arr[idx])

            # Never treat two missing-image placeholders (identical gray boxes) as matching visually!
            if both_miss_img and ct < 0.45:
                pn *= 0.25
            if both_miss_txt and ci < 0.62:
                pn *= 0.25
            # If one side is missing image and the other is missing text, require cross-modal or strong evidence
            if (q_img[u, 0] > 0.5 and q_txt[v, 0] > 0.5) or (q_txt[u, 0] > 0.5 and q_img[v, 0] > 0.5):
                pn *= 0.40

            aud = None
            has_conf = False
            p_cal = pn
            if pn >= 0.30 or (ci >= 0.55 and ct >= 0.45):
                aud = verify_sku_consistency(
                    txts[u],
                    txts[v],
                    img_a=imgs[u] if q_img[u, 0] < 0.5 else None,
                    img_b=imgs[v] if q_img[v, 0] < 0.5 else None,
                    cos_txt=ct,
                    variants_a=records[u].get("variants") or None,
                    variants_b=records[v].get("variants") or None,
                    ocr_a=ocr_txts[u],
                    ocr_b=ocr_txts[v],
                    learned_brands=learned_brands,
                )
                has_conf = bool(aud["has_conflict"])
                if aud.get("matched_variant") and not has_conf and (ci >= 0.50 or q_img[u, 0] > 0.5 or q_img[v, 0] > 0.5) and ct >= 0.40:
                    p_eff = max(pn, min(0.92, 0.40 * max(0.55, ci) + 0.60 * max(0.55, ct) + 0.12))
                else:
                    p_eff = pn
                p_cal = apply_sku_calibration(p_eff, aud)

                # Instant 1-Shot Episodic Memory Precedent Recall (if human previously taught this pair)
                if lake is not None:
                    prec = lake.recall_precedent(e_txt[u], e_txt[v], txts[u], txts[v])
                    if prec.get("matched"):
                        p_cal = apply_precedent_memory(p_cal, prec, has_sku_conflict=has_conf)
                        if int(prec["label"]) == 0:
                            has_conf = True

                # Extreme Price-Outlier Sanity Guard (e.g. 45k case/fake/sample vs 5.5M retail authentic item!)
                pu = records[u].get("price_num")
                pv_price = records[v].get("price_num")
                if (not has_conf) and pu and pv_price and pu >= 1000 and pv_price >= 1000:
                    p_ratio = max(pu, pv_price) / float(max(min(pu, pv_price), 1))
                    if p_ratio >= 5.5 and p_cal < 0.80:
                        p_cal = round(p_cal * 0.42, 4)
                        has_conf = True
                        aud["has_conflict"] = True
                        aud["conflicts"].append(
                            {
                                "code": "extreme_price_outlier",
                                "severity": "medium",
                                "title": "Chênh lệch giá bất thường (>5.5x)",
                                "detail": f"Giá chênh {p_ratio:.1f}x ({format_price_vnd(min(pu, pv_price))} vs {format_price_vnd(max(pu, pv_price))}) — nghi vấn phụ kiện / bản mini / hàng khác quy cách",
                            }
                        )

                if has_conf and (pn >= 0.30 or ci >= 0.65 or ct >= 0.65):
                    blocked_conflicts.append(
                        {
                            "title_a": txts[u],
                            "title_b": txts[v],
                            "image_a": records[u]["image_url"],
                            "image_b": records[v]["image_url"],
                            "neural_prob": round(pn, 4),
                            "calibrated_prob": round(p_cal, 4),
                            "cos_img": round(ci, 3),
                            "cos_txt": round(ct, 3),
                            "reasons": [f"{c['title']}: {c['detail']}" for c in aud["conflicts"]],
                        }
                    )

            nam_edges.append((u, v, p_cal, has_conf))
            naive_edges.append((u, v, pv, False))
            edge_details[(u, v)] = {
                "p_nam": p_cal,
                "p_neural": pn,
                "p_naive": pv,
                "g_img": gi,
                "g_txt": gt,
                "g_cross": float(g_cross_arr[idx]),
                "matched_variant": aud.get("matched_variant") if aud else None,
            }
    t_stage2 = (time.perf_counter() - t2) * 1000.0

    # 4. Run transitive-safe clustering for NAM-PM (with full cross-cluster OCR + Learned-Brand SKU enforcement) and Naive Fusion
    vars_list = [r.get("variants") or [] for r in records]
    learned_brands_cl = getattr(engine, "lake", None).discover_emerging_brands() if getattr(engine, "lake", None) is not None else set()
    labels_nam = _agglomerative_cluster(
        n, nam_edges, th_nam, txts=txts, variants_list=vars_list,
        enforce_sku_check=True, ocr_txts=ocr_txts, learned_brands=learned_brands_cl,
        miss_img_mask=[bool(q_img[i, 0] > 0.5) for i in range(n)],
        miss_txt_mask=[bool(q_txt[i, 0] > 0.5) for i in range(n)],
    )
    labels_naive = _agglomerative_cluster(n, naive_edges, th_naive)

    # Group items by cluster
    grouped: Dict[int, List[int]] = {}
    for i, cid in enumerate(labels_nam):
        grouped.setdefault(cid, []).append(i)

    duplicate_clusters: List[Dict[str, Any]] = []
    singletons: List[Dict[str, Any]] = []
    rows_for_export: List[Dict[str, Any]] = []

    # Sort clusters: largest first, then highest internal confidence
    ordered_cids = sorted(grouped.keys(), key=lambda c: (-len(grouped[c]), c))

    dup_idx = 0
    for cid in ordered_cids:
        members = grouped[cid]
        # Compute internal pairwise stats
        in_scores, in_gi, in_gt, matched_vars = [], [], [], []
        for a_i in range(len(members)):
            for b_i in range(a_i + 1, len(members)):
                u, v = members[a_i], members[b_i]
                key = (u, v) if u < v else (v, u)
                if key in edge_details:
                    ed = edge_details[key]
                    in_scores.append(ed["p_nam"])
                    in_gi.append(ed["g_img"])
                    in_gt.append(ed["g_txt"])
                    if ed.get("matched_variant"):
                        matched_vars.append(ed["matched_variant"]["variant"])

        # Order members by price ascending (cheapest shop on top!), then clean items first
        members_sorted = sorted(
            members,
            key=lambda i: (
                records[i]["price_num"] if records[i]["price_num"] is not None else 10**12,
                1 if records[i].get("noise_tag", "Sạch") != "Sạch" else 0,
            ),
        )

        prices = [records[i]["price_num"] for i in members_sorted if records[i]["price_num"] is not None]
        min_p = min(prices) if prices else None
        max_p = max(prices) if prices else None
        spread = (max_p - min_p) if (min_p is not None and max_p is not None and max_p > min_p) else None

        # Canonical title = cleanest/longest non-spam title in cluster
        canon_member = min(
            members_sorted,
            key=lambda i: (1 if q_txt[i, 0] > 0.5 else 0, q_txt[i, 3], -len(txts[i])),
        )
        canonical_title = txts[canon_member] or "(Không có tiêu đề)"
        avg_score = round(float(np.mean(in_scores)), 4) if in_scores else 1.0
        avg_gi = round(float(np.mean(in_gi)), 4) if in_gi else 0.5
        avg_gt = round(float(np.mean(in_gt)), 4) if in_gt else 0.5

        member_dicts = []
        for rank_in_c, i in enumerate(members_sorted):
            r = records[i]
            m_item = {
                "id": r["id"],
                "title": r["title"] if r["title"] else "(Tiêu đề trống)",
                "source": r.get("source", "Lazada VN"),
                "price": format_price_vnd(r["price_num"], r.get("price_raw", "")),
                "price_num": r["price_num"],
                "image_url": r["image_url"],
                "page_url": r.get("page_url", ""),
                "noise_tag": r.get("noise_tag", "Sạch"),
                "is_cheapest": bool(min_p is not None and r["price_num"] == min_p and len(members_sorted) >= 2 and rank_in_c == 0),
                "img_missing": bool(q_img[i, 0] > 0.5),
                "txt_missing": bool(q_txt[i, 0] > 0.5),
            }
            member_dicts.append(m_item)

        if len(members_sorted) >= 2:
            dup_idx += 1
            cluster_code = f"SKU-{dup_idx:03d}"
            duplicate_clusters.append(
                {
                    "cluster_id": cluster_code,
                    "size": len(members_sorted),
                    "canonical_title": canonical_title,
                    "canonical_image": records[canon_member]["image_url"],
                    "avg_match_prob": avg_score,
                    "avg_g_img": avg_gi,
                    "avg_g_txt": avg_gt,
                    "min_price": format_price_vnd(min_p) if min_p else "",
                    "max_price": format_price_vnd(max_p) if max_p else "",
                    "price_spread": format_price_vnd(spread) if spread else "",
                    "matched_variants": sorted(set(matched_vars)),
                    "items": member_dicts,
                }
            )
            for m in member_dicts:
                rows_for_export.append(
                    {
                        "cluster_id": cluster_code,
                        "trang_thai": "Nhóm trùng lặp",
                        "so_shop_trong_nhom": len(members_sorted),
                        "ten_chuan_cum": canonical_title,
                        "ten_tin_dang": m["title"],
                        "san_shop": m["source"],
                        "gia_ban": m["price"],
                        "gia_so_vnd": m["price_num"] or "",
                        "gia_re_nhat_cum": format_price_vnd(min_p) if min_p else "",
                        "chenh_lech_gia": format_price_vnd(spread) if spread else "",
                        "diem_nam_pm": f"{avg_score * 100:.1f}%",
                        "g_img": f"{avg_gi * 100:.0f}%",
                        "g_txt": f"{avg_gt * 100:.0f}%",
                        "nhieu_phat_hien": m["noise_tag"],
                        "link": m["page_url"],
                    }
                )
        else:
            m = member_dicts[0]
            singletons.append(m)
            rows_for_export.append(
                {
                    "cluster_id": f"UNIQUE-{len(singletons):03d}",
                    "trang_thai": "Sản phẩm đơn lẻ",
                    "so_shop_trong_nhom": 1,
                    "ten_chuan_cum": m["title"],
                    "ten_tin_dang": m["title"],
                    "san_shop": m["source"],
                    "gia_ban": m["price"],
                    "gia_so_vnd": m["price_num"] or "",
                    "gia_re_nhat_cum": m["price"],
                    "chenh_lech_gia": "",
                    "diem_nam_pm": "100.0%",
                    "g_img": "-",
                    "g_txt": "-",
                    "nhieu_phat_hien": m["noise_tag"],
                    "link": m["page_url"],
                }
            )

    # Optional honest Ground-Truth clustering benchmark (when gt_cluster is provided!)
    gt_list = [r.get("gt_cluster") for r in records]
    metrics = None
    if all(g is not None and str(g).strip() != "" for g in gt_list):
        gt_strs = [str(g) for g in gt_list]
        m_nam = _pairwise_clustering_metrics(gt_strs, labels_nam)
        m_naive = _pairwise_clustering_metrics(gt_strs, labels_naive)
        metrics = {
            "nampm": m_nam,
            "naive": m_naive,
            "gt_clusters": len(set(gt_strs)),
            "nampm_clusters": len(set(labels_nam)),
            "naive_clusters": len(set(labels_naive)),
        }

    blocked_conflicts.sort(key=lambda x: -x["neural_prob"])
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "summary": {
            "total_items": n,
            "total_clusters": len(duplicate_clusters) + len(singletons),
            "duplicate_clusters": len(duplicate_clusters),
            "duplicate_items": sum(c["size"] for c in duplicate_clusters),
            "singleton_count": len(singletons),
            "blocked_conflicts_count": len(blocked_conflicts),
            "candidate_edges": M,
            "naive_total_clusters": len(set(labels_naive)),
            "threshold": round(th_nam, 3),
            "encode_ms": round(t_enc, 1),
            "blocking_ms": round(t_block, 2),
            "stage2_ms": round(t_stage2, 2),
            "total_ms": total_ms,
        },
        "clusters": duplicate_clusters,
        "singletons": singletons,
        "blocked_conflicts": blocked_conflicts[:12],
        "metrics": metrics,
        "rows_for_export": rows_for_export,
    }


def build_realistic_benchmark_batch(
    engine: Any,
    num_products: int = 12,
    noisy_mode: bool = True,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build a realistic messy multi-marketplace dump (30-40 listings) from real Lazada VN products.

    Includes:
      - Multi-shop duplicate listings (different seller titles, prices, angles, plus realistic
        Vietnamese marketplace noise: sale banners, blur, missing image, Shopee spam, missing title!)
      - Same-category singletons & hard sibling products (e.g. Sunhouse SHD6011 vs SHD6015) to
        test that NAM-PM merges true duplicates WITHOUT falsely merging sibling SKUs!
    """
    rng = random.Random(seed)
    vn_items = [it for it in engine.catalog_items if it["category"] != "extension_clip"]
    if not vn_items:
        return []

    # Prioritize recognizable multi-SKU / iconic VN products first so the demo is super clear!
    priority_kws = ["shd6011", "shd6015", "cerave", "camera", "sunhouse", "samsung", "dầu gội", "mũ nồi"]
    picked: List[Dict[str, Any]] = []
    used_ids = set()
    for kw in priority_kws:
        for it in vn_items:
            if it["id"] not in used_ids and kw in it["title"].lower():
                picked.append(it)
                used_ids.add(it["id"])
                break
    rest = [it for it in vn_items if it["id"] not in used_ids]
    rng.shuffle(rest)
    while len(picked) < min(num_products + 4, len(vn_items)) and rest:
        picked.append(rest.pop())

    dup_pool = picked[:num_products]
    singleton_pool = picked[num_products : num_products + 4]

    shops_pool = ["Shopee Mall", "Lazada LazMall", "Tiki Trading", "Shopee Giá Sốc", "Lazada Store"]
    noise_options = [
        ("banner", "clean", "Ảnh dính khung sale"),
        ("clean", "spam", "Tiêu đề spam Shopee"),
        ("missing", "clean", "Thiếu ảnh sản phẩm"),
        ("clean", "missing", "Thiếu tiêu đề"),
        ("blur", "clean", "Ảnh mờ độ phân giải thấp"),
    ]

    records: List[Dict[str, Any]] = []
    rec_i = 0

    for p_idx, item in enumerate(dup_pool):
        base_price = rng.choice([79000, 125000, 189000, 249000, 345000, 469000, 590000, 890000])
        im1 = Image.open(item["image_path"]).convert("RGB")
        im2 = Image.open(item["alt_image_path"]).convert("RGB")

        # Listing 1: Clean reference on Marketplace 1
        rec_i += 1
        p1 = base_price + rng.choice([-15000, 0, 12000, 25000])
        records.append(
            {
                "id": f"demo_{rec_i}",
                "gt_cluster": item["id"],
                "title": item["title"],
                "pil_img": im1,
                "image_url": item["image_url"],
                "price_num": max(15000, p1),
                "price_raw": format_price_vnd(max(15000, p1)),
                "source": shops_pool[0],
                "page_url": "",
                "noise_tag": "Sạch",
            }
        )

        # Listing 2: Different angle + seller rewrite (+ optional real-world noise!)
        rec_i += 1
        im_b = im2.copy()
        title_b = item["alt_title"] or item["title"]
        n_tag = "Sạch (Góc chụp 2)"
        if noisy_mode:
            im_m, tx_m, label_n = noise_options[p_idx % len(noise_options)]
            if im_m != "clean":
                im_b, _ = corrupt_image(im_b, random.Random(seed + rec_i), mode=im_m, severity=0.85)
            if tx_m == "spam":
                tags = rng.sample(VN_SPAM_KEYWORDS, k=2)
                title_b = f"[{tags[0].upper()}] {title_b} {tags[1]}"
            elif tx_m != "clean":
                title_b, _ = corrupt_text(title_b, random.Random(seed + rec_i), mode=tx_m, severity=0.85)
            n_tag = label_n

        p2 = base_price + rng.choice([-35000, -20000, -10000, 18000, 42000])
        from src.web_app import _img_to_data_url  # local import to avoid circularity at module load
        records.append(
            {
                "id": f"demo_{rec_i}",
                "gt_cluster": item["id"],
                "title": title_b,
                "pil_img": im_b,
                "image_url": _img_to_data_url(im_b, max_side=200) if noisy_mode else item["alt_image_url"],
                "price_num": max(15000, p2),
                "price_raw": format_price_vnd(max(15000, p2)),
                "source": shops_pool[(p_idx % 4) + 1],
                "page_url": "",
                "noise_tag": n_tag,
            }
        )

        # Add a 3rd shop listing for the first 5 products to create rich 3-shop price comparisons!
        if p_idx < 5:
            rec_i += 1
            im3 = im1.copy()
            t3 = item["title"]
            tag3 = "Sạch"
            if noisy_mode:
                im3, _ = corrupt_image(im3, random.Random(seed + 500 + rec_i), mode="banner", severity=0.8)
                t3 = f"[FREESHIP HOÀN XU] {item['alt_title'] or item['title']}"
                tag3 = "Banner + Spam nhẹ"
            p3 = base_price + rng.choice([-28000, 35000, 55000])
            records.append(
                {
                    "id": f"demo_{rec_i}",
                    "gt_cluster": item["id"],
                    "title": t3,
                    "pil_img": im3,
                    "image_url": _img_to_data_url(im3, max_side=200) if noisy_mode else item["image_url"],
                    "price_num": max(15000, p3),
                    "price_raw": format_price_vnd(max(15000, p3)),
                    "source": shops_pool[(p_idx + 2) % len(shops_pool)],
                    "page_url": "",
                    "noise_tag": tag3,
                }
            )

    # Add singleton products (should remain isolated, NOT falsely merged!)
    for s_idx, item in enumerate(singleton_pool):
        rec_i += 1
        ps = rng.choice([99000, 215000, 410000, 750000])
        records.append(
            {
                "id": f"demo_{rec_i}",
                "gt_cluster": item["id"],
                "title": item["title"],
                "pil_img": Image.open(item["image_path"]).convert("RGB"),
                "image_url": item["image_url"],
                "price_num": ps,
                "price_raw": format_price_vnd(ps),
                "source": shops_pool[s_idx % len(shops_pool)],
                "page_url": "",
                "noise_tag": "Sạch",
            }
        )

    rng.shuffle(records)
    return records


def parse_uploaded_table(
    raw_bytes: bytes,
    filename: str,
    engine: Any,
    max_rows: int = 120,
) -> List[Dict[str, Any]]:
    """Parse an uploaded .csv or .xlsx product table into clustering records."""
    fname = (filename or "").lower()
    if fname.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        df = None
        for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                break
            except Exception:
                continue
        if df is None:
            raise ValueError("Không thể đọc định dạng file CSV. Hãy lưu file ở chuẩn UTF-8.")

    if df.empty:
        raise ValueError("File tải lên không có dòng dữ liệu nào.")

    # Flexible column name matching (Vietnamese & English)
    col_map = {str(c).strip().lower(): c for c in df.columns}

    def pick_col(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        for k, orig in col_map.items():
            if any(cand in k for cand in candidates):
                return orig
        return None

    c_title = pick_col(["title", "ten_san_pham", "tên sản phẩm", "name", "product_name", "san_pham", "tieu_de"])
    if c_title is None:
        raise ValueError("File cần có ít nhất cột tiêu đề sản phẩm (ví dụ: title hoặc ten_san_pham).")
    c_img = pick_col(["image_url", "image_path", "image", "anh", "ảnh", "hinh_anh", "img"])
    c_price = pick_col(["price", "gia", "giá", "gia_ban"])
    c_source = pick_col(["source", "san", "sàn", "shop", "platform", "cua_hang"])
    c_url = pick_col(["page_url", "url", "link"])
    c_var = pick_col(["variants", "phan_loai", "phân loại", "loai"])
    c_gt = pick_col(["group_id", "sku_id", "gt_cluster", "ma_nhom"])

    df = df.head(max_rows).fillna("")

    from src.web_app import VN_IMG_DIR, CLIPPED_DIR, _decode_data_url_or_fetch, _img_to_data_url, _sanitize_http_url

    vn_root = VN_IMG_DIR.resolve()
    clip_root = CLIPPED_DIR.resolve()

    def _load_row_img(img_val: str) -> Tuple[Image.Image, str, str]:
        s = str(img_val or "").strip()
        if not s:
            im = make_missing_image((224, 224))
            return im, _img_to_data_url(im, max_side=160), "Chỉ có văn bản (không ảnh)"
        # Confine local catalog/clipped image references strictly inside allowed directories (blocks path traversal!)
        if s.startswith("/catalog-img/"):
            rel = s[len("/catalog-img/") :].lstrip("/\\")
            p = (vn_root / rel).resolve()
            if p.is_relative_to(vn_root) and p.exists() and p.is_file():
                return Image.open(p).convert("RGB"), f"/catalog-img/{p.name}", "Sạch"
        if s.startswith("/clipped-img/"):
            rel = s[len("/clipped-img/") :].lstrip("/\\")
            p = (clip_root / rel).resolve()
            if p.is_relative_to(clip_root) and p.exists() and p.is_file():
                return Image.open(p).convert("RGB"), f"/clipped-img/{p.name}", "Sạch"
        if s.startswith(("http://", "https://", "data:image")):
            im = _decode_data_url_or_fetch(s if s.startswith("data:") else None, s if s.startswith("http") else None)
            if im is not None:
                return im, _img_to_data_url(im, max_side=180), "Sạch"
        im = make_missing_image((224, 224))
        return im, _img_to_data_url(im, max_side=160), "Ảnh lỗi / không tải được"

    raw_rows = df.to_dict(orient="records")

    def _build_one(idx_row: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, row = idx_row
        title = str(row.get(c_title, "")).strip()
        img_val = str(row.get(c_img, "")) if c_img else ""
        im, img_url, n_tag = _load_row_img(img_val)
        p_raw = str(row.get(c_price, "")).strip() if c_price else ""
        p_num = parse_price_vnd(p_raw)
        var_raw = str(row.get(c_var, "")).strip() if c_var else ""
        variants = [v.strip() for v in re.split(r"[|,;]", var_raw) if v.strip()] if var_raw else []
        gt = str(row.get(c_gt, "")).strip() if c_gt else None
        return {
            "id": f"csv_{idx + 1}",
            "gt_cluster": gt if gt else None,
            "title": title,
            "pil_img": im,
            "image_url": img_url,
            "price_num": p_num,
            "price_raw": p_raw,
            "source": str(row.get(c_source, "Tải lên CSV")).strip() or "Tải lên CSV",
            "page_url": str(row.get(c_url, "")).strip() if c_url else "",
            "variants": variants,
            "noise_tag": n_tag if title else "Thiếu tiêu đề",
        }

    with ThreadPoolExecutor(max_workers=10) as pool:
        records = list(pool.map(_build_one, enumerate(raw_rows)))
    return [r for r in records if r["title"] or not (r["noise_tag"].startswith("Chỉ có văn bản") or r["noise_tag"].startswith("Ảnh lỗi"))]


def export_clusters_csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    """Export clustered results as UTF-8-BOM CSV so Excel on Windows renders Vietnamese perfectly."""
    buf = io.StringIO()
    if not rows:
        return b""
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def build_sample_csv_bytes(engine: Any) -> bytes:
    """Generate a realistic downloadable Vietnamese CSV template (Shopee + Lazada + Tiki, 22 rows,
    with real catalog images, prices, typos/spam, sibling SKUs like SHD6011 vs SHD6015 & CeraVe)
    so users can inspect in Excel and upload directly to test batch deduplication!"""
    rows = []
    vn_items = [it for it in engine.catalog_items if it["category"] != "extension_clip"]

    def find_kw(kw: str) -> Optional[Dict[str, Any]]:
        return next((it for it in vn_items if kw in it["title"].lower()), None)

    shd11 = find_kw("shd6011") or vn_items[0]
    shd15 = find_kw("shd6015") or vn_items[1]
    cerave = find_kw("cerave") or vn_items[2]
    cam = find_kw("camera") or vn_items[3]
    mu = find_kw("mũ nồi") or vn_items[4]
    shampoo = find_kw("dầu gội") or vn_items[5]

    sample_entries = [
        # Cluster 1: Sunhouse SHD6011 across 3 shops (with spam & price difference!)
        ("G_SHD6011", shd11["title"], shd11["image_url"], "689.000₫", "LazMall", ""),
        ("G_SHD6011", f"[FREESHIP HOÀN XU] {shd11['alt_title']}", shd11["alt_image_url"], "645.000₫", "Shopee Giá Sốc", ""),
        ("G_SHD6011", "Bếp hồng ngoại Sunhouse SHD6011 2000W chính hãng tặng vỉ nướng", "", "715.000₫", "Tiki Trading", ""),
        # Hard Sibling Negative (must stay separate from SHD6011!)
        ("G_SHD6015", shd15["title"], shd15["image_url"], "799.000₫", "LazMall", ""),
        # Cluster 2: CeraVe Blue Lotion (2 shops) vs CeraVe Green Foaming Cleanser (must stay separate!)
        ("G_CERAVE_LOTION", cerave["title"], cerave["image_url"], "415.000₫", "LazMall CeraVe", ""),
        ("G_CERAVE_LOTION", "[CHÍNH HÃNG] Sữa dưỡng ẩm CeraVe Daily Moisturizing Lotion 473ml toàn thân", cerave["alt_image_url"], "389.000₫", "Shopee Mall", ""),
        ("G_CERAVE_CLEANSER", "Sữa rửa mặt tạo bọt cho da dầu CeraVe Foaming Facial Cleanser 473ml", "", "403.000₫", "Shopee Mall", ""),
        # Cluster 3: Camera across 3 shops (1 missing title!)
        ("G_CAMERA", cam["title"], cam["image_url"], "299.000₫", "Lazada VN", ""),
        ("G_CAMERA", f"[XẢ KHO] {cam['alt_title']}", cam["alt_image_url"], "265.000₫", "Shopee VN", ""),
        ("G_CAMERA", "", cam["image_url"], "312.000₫", "Tiki VN", ""),
        # Cluster 4: Mũ nồi (2 shops)
        ("G_MU", mu["title"], mu["image_url"], "85.000₫", "Lazada VN", ""),
        ("G_MU", mu["alt_title"], mu["alt_image_url"], "72.000₫", "Shopee VN", ""),
        # Cluster 5: Dầu gội (2 shops)
        ("G_SHAMPOO", shampoo["title"], shampoo["image_url"], "149.000₫", "Lazada VN", ""),
        ("G_SHAMPOO", f"[HOT SALE] {shampoo['alt_title']}", shampoo["alt_image_url"], "129.000₫", "Shopee VN", ""),
        # Cluster 6: Mediheal multi-variant vs single scrub
        ("G_MEDIHEAL_SCRUB", "MEDIHEAL Son Dưỡng Môi Pantenolips 10ml", "", "75.000₫", "Shopee Mall", "Sleeping Mask (mới)|LipScrub (mới)|Healbalm (mới)"),
        ("G_MEDIHEAL_SCRUB", "Tẩy Tế Bào Chết Môi Mediheal Pantenolips Scrub 10ml", "", "74.000₫", "Shopee VN", ""),
    ]

    for gt, title, img_u, price, src, var in sample_entries:
        rows.append(
            {
                "group_id": gt,
                "title": title,
                "image_url": img_u,
                "price": price,
                "source": src,
                "variants": var,
            }
        )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["group_id", "title", "image_url", "price", "source", "variants"])
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")
