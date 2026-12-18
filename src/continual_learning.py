"""Part 5: Persistent Live Data Lake, Active Learning Feedback Loop & Continual Learning Engine.

Eliminates static dependency on the initial training set (T0) by providing:
  1. Unlimited SQLite-backed Live Data Lake (`data/live_lake/lake.db`) for ingested marketplace items
     (replaces the 150-item truncation cap in clips.json).
  2. Prototype-based Out-of-Distribution (OOD) distance scoring against seen training prototypes.
  3. Active Learning Uncertainty Queue (automatically captures uncertain / OOD / modality-disagreement
     pairs encountered during real usage and prioritizes them for minimal human review).
  4. Autonomous Teacher-Student Pair Harvester (`harvest_weak_pairs`): mines real candidate positives
     and hard negatives from newly collected products in ANY unseen domain and auto-labels high-confidence
     pairs using the Domain-Agnostic Teacher (Cross-Encoder + Attribute Verifier).
  5. Continual Incremental Trainer (`run_incremental_update`) with Experience Replay (T0 + T_new),
     L2 Anchor Regularization (prevents catastrophic forgetting), Temperature Recalibration,
     versioned checkpoints, Promotion Gate, and Rollback!
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from src.attribute_verifier import apply_sku_calibration, verify_sku_consistency
from src.config import CHECKPOINT_DIR, DATA_DIR, EMBED_DIM
from src.cross_reranker import compute_lexical_alignment_features
from src.models import NAMPMv2, fit_temperature_scaling
from src.noise_engine import apply_domain_cue_scaler

DEFAULT_LAKE_DIR = DATA_DIR / "live_lake"
DEFAULT_VERSIONS_DIR = CHECKPOINT_DIR / "versions"


def _arr_to_blob(arr: Optional[np.ndarray]) -> Optional[bytes]:
    if arr is None:
        return None
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr, dtype=np.float32), allow_pickle=False)
    return buf.getvalue()


def _blob_to_arr(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if not blob:
        return None
    return np.load(io.BytesIO(blob), allow_pickle=False).astype(np.float32)


def _pair_key(title_a: str, title_b: str) -> str:
    a = (title_a or "").strip().lower()
    b = (title_b or "").strip().lower()
    lo, hi = (a, b) if a <= b else (b, a)
    return hashlib.sha1(f"{lo}||{hi}".encode("utf-8")).hexdigest()[:24]


def pack_pair_feature_dict(
    e_i1: np.ndarray,
    e_i2: np.ndarray,
    e_t1: np.ndarray,
    e_t2: np.ndarray,
    q_i1: np.ndarray,
    q_i2: np.ndarray,
    q_t1: np.ndarray,
    q_t2: np.ndarray,
    cross_feats: np.ndarray,
) -> bytes:
    """Serialize all pair tensors into one compact float32 npz bytes blob for SQLite persistence."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        e_i1=np.asarray(e_i1, dtype=np.float32),
        e_i2=np.asarray(e_i2, dtype=np.float32),
        e_t1=np.asarray(e_t1, dtype=np.float32),
        e_t2=np.asarray(e_t2, dtype=np.float32),
        q_i1=np.asarray(q_i1, dtype=np.float32),
        q_i2=np.asarray(q_i2, dtype=np.float32),
        q_t1=np.asarray(q_t1, dtype=np.float32),
        q_t2=np.asarray(q_t2, dtype=np.float32),
        cross_feats=np.asarray(cross_feats, dtype=np.float32),
    )
    return buf.getvalue()


def unpack_pair_feature_blob(blob: bytes) -> Dict[str, np.ndarray]:
    z = np.load(io.BytesIO(blob), allow_pickle=False)
    return {k: z[k].astype(np.float32) for k in z.files}


def compute_ood_score(
    e_img: Optional[np.ndarray],
    e_txt: Optional[np.ndarray],
    proto_img: Optional[np.ndarray],
    proto_txt: Optional[np.ndarray],
    top_k: int = 3,
) -> float:
    """Estimate Out-of-Distribution distance in [0, 1] relative to nearest seen training prototypes."""
    sims: List[float] = []
    if e_img is not None and proto_img is not None and len(proto_img) > 0:
        if float(np.linalg.norm(e_img)) > 1e-5:
            s_i = proto_img.astype(np.float32) @ e_img.astype(np.float32)
            k = min(top_k, len(s_i))
            top_vals = np.partition(s_i, -k)[-k:]
            # Emphasize nearest prototype (0.80 * max + 0.20 * top-k mean) so in-domain clusters stay low-OOD
            sims.append(0.80 * float(top_vals.max()) + 0.20 * float(top_vals.mean()))
    if e_txt is not None and proto_txt is not None and len(proto_txt) > 0:
        if float(np.linalg.norm(e_txt)) > 1e-5:
            s_t = proto_txt.astype(np.float32) @ e_txt.astype(np.float32)
            k = min(top_k, len(s_t))
            top_vals = np.partition(s_t, -k)[-k:]
            sims.append(0.80 * float(top_vals.max()) + 0.20 * float(top_vals.mean()))
    if not sims:
        return 0.5
    mean_sim = float(np.mean(sims))
    ood = float(np.clip((0.78 - mean_sim) / 0.55, 0.0, 1.0))
    return round(ood, 4)


class LiveDataLake:
    """SQLite-backed Persistent Data Lake + Active Learning Queue + Continual Learning Manager."""

    def __init__(
        self,
        lake_dir: Path = DEFAULT_LAKE_DIR,
        versions_dir: Path = DEFAULT_VERSIONS_DIR,
    ):
        self.lake_dir = Path(lake_dir)
        self.versions_dir = Path(versions_dir)
        self.lake_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.lake_dir / "lake.db"
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 20000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS items (
                    item_id TEXT PRIMARY KEY,
                    dedup_key TEXT UNIQUE,
                    title TEXT NOT NULL,
                    ocr_text TEXT DEFAULT '',
                    price TEXT DEFAULT '',
                    source TEXT DEFAULT '',
                    page_url TEXT DEFAULT '',
                    category TEXT DEFAULT 'live_ingested',
                    variants_json TEXT DEFAULT '[]',
                    image_path TEXT DEFAULT '',
                    image_url TEXT DEFAULT '',
                    ood_score REAL DEFAULT 0.0,
                    emb_img BLOB,
                    emb_txt BLOB,
                    q_img BLOB,
                    q_txt BLOB,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS labeled_pairs (
                    pair_id TEXT PRIMARY KEY,
                    pair_key TEXT UNIQUE,
                    title_a TEXT NOT NULL,
                    title_b TEXT NOT NULL,
                    ocr_a TEXT DEFAULT '',
                    ocr_b TEXT DEFAULT '',
                    label INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    weight REAL DEFAULT 1.0,
                    domain TEXT DEFAULT 'live',
                    note TEXT DEFAULT '',
                    feat_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS uncertain_queue (
                    queue_id TEXT PRIMARY KEY,
                    pair_key TEXT UNIQUE,
                    title_a TEXT NOT NULL,
                    title_b TEXT NOT NULL,
                    ocr_a TEXT DEFAULT '',
                    ocr_b TEXT DEFAULT '',
                    img_a_url TEXT DEFAULT '',
                    img_b_url TEXT DEFAULT '',
                    pred_prob REAL NOT NULL,
                    uncertainty REAL NOT NULL,
                    ood_score REAL NOT NULL,
                    disagreement REAL DEFAULT 0.0,
                    domain TEXT DEFAULT 'live',
                    status TEXT DEFAULT 'pending',
                    feat_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    version_id TEXT PRIMARY KEY,
                    checkpoint_path TEXT NOT NULL,
                    parent_version TEXT DEFAULT '',
                    n_human_pairs INTEGER DEFAULT 0,
                    n_pseudo_pairs INTEGER DEFAULT 0,
                    n_replay_pairs INTEGER DEFAULT 0,
                    t0_auc_before REAL DEFAULT 0.0,
                    t0_auc_after REAL DEFAULT 0.0,
                    tnew_f1_before REAL DEFAULT 0.0,
                    tnew_f1_after REAL DEFAULT 0.0,
                    temperature REAL DEFAULT 1.0,
                    threshold REAL DEFAULT 0.5,
                    promoted INTEGER DEFAULT 0,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # 1. Unlimited Live Item Ingestion
    # ------------------------------------------------------------------
    def ingest_item(
        self,
        item_id: str,
        title: str,
        e_img: Optional[np.ndarray],
        e_txt: Optional[np.ndarray],
        q_img: Optional[np.ndarray],
        q_txt: Optional[np.ndarray],
        ocr_text: str = "",
        price: str = "",
        source: str = "live",
        page_url: str = "",
        category: str = "live_ingested",
        variants: Optional[List[str]] = None,
        image_path: str = "",
        image_url: str = "",
        ood_score: float = 0.0,
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()
        clean_url = (page_url or "").strip()
        dkey = hashlib.sha1(f"{clean_title.lower()}|{clean_url}".encode("utf-8")).hexdigest()[:24]
        now = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            row = conn.execute("SELECT item_id FROM items WHERE dedup_key = ?", (dkey,)).fetchone()
            if row is not None:
                existing_id = row["item_id"]
                conn.execute(
                    """
                    UPDATE items SET ocr_text = COALESCE(NULLIF(?, ''), ocr_text),
                                     price = COALESCE(NULLIF(?, ''), price),
                                     variants_json = ?,
                                     ood_score = ?
                    WHERE item_id = ?
                    """,
                    (ocr_text, price, json.dumps(variants or [], ensure_ascii=False), float(ood_score), existing_id),
                )
                return {"item_id": existing_id, "inserted": False}

            conn.execute(
                """
                INSERT INTO items (
                    item_id, dedup_key, title, ocr_text, price, source, page_url, category,
                    variants_json, image_path, image_url, ood_score, emb_img, emb_txt, q_img, q_txt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    dkey,
                    clean_title,
                    ocr_text,
                    price,
                    source,
                    clean_url,
                    category,
                    json.dumps(variants or [], ensure_ascii=False),
                    image_path,
                    image_url,
                    float(ood_score),
                    _arr_to_blob(e_img),
                    _arr_to_blob(e_txt),
                    _arr_to_blob(q_img),
                    _arr_to_blob(q_txt),
                    now,
                ),
            )
            return {"item_id": item_id, "inserted": True}

    def list_items(self, limit: int = 500, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM items WHERE category = ? ORDER BY created_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM items ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "item_id": r["item_id"],
                    "title": r["title"],
                    "ocr_text": r["ocr_text"],
                    "price": r["price"],
                    "source": r["source"],
                    "page_url": r["page_url"],
                    "category": r["category"],
                    "variants": json.loads(r["variants_json"] or "[]"),
                    "image_path": r["image_path"],
                    "image_url": r["image_url"],
                    "ood_score": float(r["ood_score"] or 0.0),
                    "e_img": _blob_to_arr(r["emb_img"]),
                    "e_txt": _blob_to_arr(r["emb_txt"]),
                    "q_img": _blob_to_arr(r["q_img"]),
                    "q_txt": _blob_to_arr(r["q_txt"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    # ------------------------------------------------------------------
    # 2. Active Learning Uncertain Queue & Human Feedback
    # ------------------------------------------------------------------
    def log_uncertain_pair(
        self,
        title_a: str,
        title_b: str,
        feat_blob: bytes,
        pred_prob: float,
        uncertainty: float,
        ood_score: float,
        disagreement: float = 0.0,
        ocr_a: str = "",
        ocr_b: str = "",
        img_a_url: str = "",
        img_b_url: str = "",
        domain: str = "live",
    ) -> Optional[str]:
        """Enqueue an informative uncertain/OOD pair if not already labeled or queued."""
        if not (title_a or "").strip() and not (title_b or "").strip():
            return None
        pkey = _pair_key(title_a, title_b)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            # Skip if human already labeled this exact pair
            if conn.execute("SELECT 1 FROM labeled_pairs WHERE pair_key = ? AND source = 'human_feedback'", (pkey,)).fetchone():
                return None
            existing = conn.execute("SELECT queue_id FROM uncertain_queue WHERE pair_key = ?", (pkey,)).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE uncertain_queue
                    SET pred_prob = ?, uncertainty = ?, ood_score = ?, disagreement = ?, feat_blob = ?
                    WHERE queue_id = ?
                    """,
                    (float(pred_prob), float(uncertainty), float(ood_score), float(disagreement), feat_blob, existing["queue_id"]),
                )
                return existing["queue_id"]

            qid = f"q_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO uncertain_queue (
                    queue_id, pair_key, title_a, title_b, ocr_a, ocr_b, img_a_url, img_b_url,
                    pred_prob, uncertainty, ood_score, disagreement, domain, status, feat_blob, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    qid, pkey, title_a, title_b, ocr_a, ocr_b, img_a_url, img_b_url,
                    float(pred_prob), float(uncertainty), float(ood_score), float(disagreement),
                    domain, feat_blob, now,
                ),
            )
            return qid

    def get_active_learning_queue(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return highest-priority pending pairs ranked by combined uncertainty + OOD novelty."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT queue_id, title_a, title_b, ocr_a, ocr_b, img_a_url, img_b_url,
                       pred_prob, uncertainty, ood_score, disagreement, domain, created_at
                FROM uncertain_queue
                WHERE status = 'pending'
                ORDER BY (0.60 * uncertainty + 0.30 * ood_score + 0.10 * disagreement) DESC, created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def submit_feedback(
        self,
        title_a: str,
        title_b: str,
        label: int,
        feat_blob: Optional[bytes] = None,
        queue_id: Optional[str] = None,
        ocr_a: str = "",
        ocr_b: str = "",
        domain: str = "live",
        note: str = "",
        source: str = "human_feedback",
        confidence: float = 1.0,
        weight: float = 2.5,
    ) -> Dict[str, Any]:
        """Record a verified feedback pair (human correction or confirmed match) for continual learning."""
        lbl = 1 if int(label) > 0 else 0
        now = datetime.now().isoformat(timespec="seconds")

        with self._connect() as conn:
            if queue_id and feat_blob is None:
                qrow = conn.execute("SELECT * FROM uncertain_queue WHERE queue_id = ?", (queue_id,)).fetchone()
                if qrow is None:
                    raise ValueError(f"Queue item {queue_id} not found")
                title_a = title_a or qrow["title_a"]
                title_b = title_b or qrow["title_b"]
                ocr_a = ocr_a or qrow["ocr_a"]
                ocr_b = ocr_b or qrow["ocr_b"]
                domain = qrow["domain"] or domain
                feat_blob = qrow["feat_blob"]

            if feat_blob is None:
                raise ValueError("feat_blob is required when submitting feedback outside an existing queue_id")

            pkey = _pair_key(title_a, title_b)
            existing = conn.execute("SELECT pair_id FROM labeled_pairs WHERE pair_key = ?", (pkey,)).fetchone()
            if existing is not None:
                pid = existing["pair_id"]
                conn.execute(
                    """
                    UPDATE labeled_pairs
                    SET label = ?, source = ?, confidence = ?, weight = ?, domain = ?, note = ?, feat_blob = ?, created_at = ?
                    WHERE pair_id = ?
                    """,
                    (lbl, source, float(confidence), float(weight), domain, note, feat_blob, now, pid),
                )
            else:
                pid = f"lp_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO labeled_pairs (
                        pair_id, pair_key, title_a, title_b, ocr_a, ocr_b,
                        label, source, confidence, weight, domain, note, feat_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid, pkey, title_a, title_b, ocr_a, ocr_b,
                        lbl, source, float(confidence), float(weight), domain, note, feat_blob, now,
                    ),
                )

            # Resolve matching item in uncertain queue
            conn.execute("UPDATE uncertain_queue SET status = 'resolved' WHERE pair_key = ?", (pkey,))
            if queue_id:
                conn.execute("UPDATE uncertain_queue SET status = 'resolved' WHERE queue_id = ?", (queue_id,))

        return {"pair_id": pid, "label": lbl, "source": source, "domain": domain}

    # ------------------------------------------------------------------
    # 3. Autonomous Self-Collection & Teacher-Student Pair Harvester
    # ------------------------------------------------------------------
    def harvest_weak_pairs(
        self,
        items: Sequence[Dict[str, Any]],
        cross_reranker: Any,
        domain: str = "live_harvested",
        max_pairs: int = 80,
        pos_threshold: float = 0.70,
        neg_threshold: float = 0.25,
    ) -> Dict[str, Any]:
        """Autonomously mine positive & hard-negative pairs from newly ingested unlabeled products
        using the Domain-Agnostic Teacher (Cross-Encoder + Lexical Alignment + SKU Conflict Verifier)."""
        valid = [it for it in items if it.get("e_txt") is not None and (it.get("title") or "").strip()]
        n = len(valid)
        if n < 2:
            return {"harvested_total": 0, "harvested_pos": 0, "harvested_neg": 0}

        e_imgs = np.stack(
            [it["e_img"] if it.get("e_img") is not None else np.zeros((EMBED_DIM,), dtype=np.float32) for it in valid]
        ).astype(np.float32)
        e_txts = np.stack([it["e_txt"] for it in valid]).astype(np.float32)
        q_imgs = np.stack(
            [it["q_img"] if it.get("q_img") is not None else np.array([1, 0, 0, 0, 0, 0], dtype=np.float32) for it in valid]
        ).astype(np.float32)
        q_txts = np.stack(
            [it["q_txt"] if it.get("q_txt") is not None else np.array([0, 0.5, 0.5, 0, 0, 0.9], dtype=np.float32) for it in valid]
        ).astype(np.float32)

        sim_t = e_txts @ e_txts.T
        sim_i = e_imgs @ e_imgs.T
        np.fill_diagonal(sim_t, -2.0)
        np.fill_diagonal(sim_i, -2.0)

        # Mine top-4 closest neighbors per item (captures both cross-seller duplicates AND hard siblings!)
        cand_set = set()
        k_nb = min(4, n - 1)
        for i in range(n):
            nbrs = np.argsort(-(0.65 * sim_t[i] + 0.35 * sim_i[i]))[:k_nb]
            for j in nbrs:
                a, b = (i, int(j)) if i < int(j) else (int(j), i)
                cand_set.add((a, b))
        cand_pairs = sorted(cand_set)[: max_pairs * 2]

        text_pairs = [(valid[a]["title"], valid[b]["title"]) for a, b in cand_pairs]
        ce_scores = cross_reranker.score_pairs(text_pairs, batch_size=32, symmetric=True)

        added_pos = 0
        added_neg = 0
        for (a, b), ce in zip(cand_pairs, ce_scores):
            if added_pos + added_neg >= max_pairs:
                break
            ta, tb = valid[a]["title"], valid[b]["title"]
            oa, ob = valid[a].get("ocr_text", ""), valid[b].get("ocr_text", "")
            aud = verify_sku_consistency(ta, tb, ocr_a=oa, ocr_b=ob)
            teacher_raw = float(ce["combined_text_prob"])
            ci = float(sim_i[a, b])
            has_both_img = bool(q_imgs[a, 0] < 0.5 and q_imgs[b, 0] < 0.5)
            teacher_comb = (0.72 * teacher_raw + 0.28 * max(0.0, ci)) if has_both_img else teacher_raw
            teacher_cal = apply_sku_calibration(teacher_comb, aud)

            cf_vec = np.array(
                [
                    ce["ce_prob"],
                    ce["tok_jaccard"],
                    ce["tok_containment"],
                    ce["char_ngram_dice"],
                    ce["alnum_overlap"],
                    ce["alnum_conflict_ratio"],
                ],
                dtype=np.float32,
            )
            blob = pack_pair_feature_dict(
                e_imgs[a], e_imgs[b], e_txts[a], e_txts[b],
                q_imgs[a], q_imgs[b], q_txts[a], q_txts[b],
                cf_vec,
            )

            # High-confidence pseudo-positive: strong Cross-Encoder + lexical agreement + ZERO SKU conflict
            if (
                (not aud["has_conflict"])
                and teacher_cal >= pos_threshold
                and ce["tok_containment"] >= 0.45
                and ce["alnum_conflict_ratio"] <= 0.20
            ):
                # Never overwrite an existing human_feedback label
                with self._connect() as conn:
                    pkey = _pair_key(ta, tb)
                    if conn.execute("SELECT 1 FROM labeled_pairs WHERE pair_key = ? AND source = 'human_feedback'", (pkey,)).fetchone():
                        continue
                self.submit_feedback(
                    ta, tb, label=1, feat_blob=blob, ocr_a=oa, ocr_b=ob,
                    domain=domain, note=f"Auto-harvested positive (teacher={teacher_cal:.3f})",
                    source="teacher_pseudo", confidence=teacher_cal, weight=1.0,
                )
                added_pos += 1
            # High-confidence hard pseudo-negative: explicit SKU conflict OR very low teacher score
            elif aud["has_conflict"] or teacher_cal <= neg_threshold:
                with self._connect() as conn:
                    pkey = _pair_key(ta, tb)
                    if conn.execute("SELECT 1 FROM labeled_pairs WHERE pair_key = ? AND source = 'human_feedback'", (pkey,)).fetchone():
                        continue
                reason = aud["conflicts"][0]["title"] if aud["has_conflict"] else f"teacher={teacher_cal:.3f}"
                self.submit_feedback(
                    ta, tb, label=0, feat_blob=blob, ocr_a=oa, ocr_b=ob,
                    domain=domain, note=f"Auto-harvested hard negative ({reason})",
                    source="teacher_pseudo", confidence=1.0 - teacher_cal, weight=1.1 if aud["has_conflict"] else 0.9,
                )
                added_neg += 1

        return {
            "harvested_total": added_pos + added_neg,
            "harvested_pos": added_pos,
            "harvested_neg": added_neg,
        }

    # ------------------------------------------------------------------
    # 4. Continual Learning Update with Experience Replay & Regression Gate
    # ------------------------------------------------------------------
    def _load_new_labeled_dataset(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT label, source, weight, domain, feat_blob FROM labeled_pairs ORDER BY created_at ASC"
            ).fetchall()
        if not rows:
            return {"n": 0}
        arrays: Dict[str, List[np.ndarray]] = {
            k: [] for k in ("e_i1", "e_i2", "e_t1", "e_t2", "q_i1", "q_i2", "q_t1", "q_t2", "cross_feats")
        }
        ys, ws, srcs = [], [], []
        for r in rows:
            d = unpack_pair_feature_blob(r["feat_blob"])
            for k in arrays:
                arrays[k].append(d[k])
            ys.append(float(r["label"]))
            ws.append(float(r["weight"]))
            srcs.append(str(r["source"]))
        out: Dict[str, Any] = {k: np.stack(v, axis=0).astype(np.float32) for k, v in arrays.items()}
        out["y"] = np.array(ys, dtype=np.float32)
        out["weight"] = np.array(ws, dtype=np.float32)
        out["sources"] = srcs
        out["n"] = len(rows)
        return out

    def run_incremental_update(
        self,
        model: NAMPMv2,
        scalers: Dict[str, np.ndarray],
        replay_buffer_path: Optional[Path] = None,
        replay_dict: Optional[Dict[str, np.ndarray]] = None,
        device: str = "cpu",
        epochs: int = 12,
        lr: float = 5e-4,
        anchor_lambda: float = 2e-2,
        max_replay_samples: int = 800,
        min_new_pairs: int = 6,
        eval_holdout_new: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Incrementally adapt NAMPMv2 on newly collected pairs (T_new) + Experience Replay (T0),
        with EWC-style L2 parameter anchor, Temperature Recalibration, and Regression Promotion Gate."""
        t0_time = time.perf_counter()
        t_new = self._load_new_labeled_dataset()
        if t_new["n"] < min_new_pairs:
            return {
                "updated": False,
                "reason": f"Cần ít nhất {min_new_pairs} cặp dữ liệu mới (hiện có {t_new['n']}). Hãy xác nhận thêm phản hồi hoặc chạy Tự thu thập cặp mới.",
                "n_new": t_new["n"],
            }

        # Load T0 Experience Replay + Holdout Regression set
        if replay_dict is not None:
            rep_src = replay_dict
        else:
            rp = Path(replay_buffer_path or (CHECKPOINT_DIR / "t0_replay_buffer.npz"))
            if not rp.exists():
                raise FileNotFoundError(f"Replay buffer not found at {rp}")
            z = np.load(rp, allow_pickle=False)
            rep_src = {k: z[k].astype(np.float32) for k in z.files}

        def _scale_dict(d: Dict[str, np.ndarray], pref: str = "") -> Dict[str, torch.Tensor]:
            cf_key = f"{pref}cf" if f"{pref}cf" in d else f"{pref}cross_feats"
            return {
                "e_i1": torch.from_numpy(d[f"{pref}e_i1"].astype(np.float32)).to(device),
                "e_i2": torch.from_numpy(d[f"{pref}e_i2"].astype(np.float32)).to(device),
                "e_t1": torch.from_numpy(d[f"{pref}e_t1"].astype(np.float32)).to(device),
                "e_t2": torch.from_numpy(d[f"{pref}e_t2"].astype(np.float32)).to(device),
                "q_i1": torch.from_numpy(apply_domain_cue_scaler(d[f"{pref}q_i1"], scalers["img_mean"], scalers["img_scale"])).to(device),
                "q_i2": torch.from_numpy(apply_domain_cue_scaler(d[f"{pref}q_i2"], scalers["img_mean"], scalers["img_scale"])).to(device),
                "q_t1": torch.from_numpy(apply_domain_cue_scaler(d[f"{pref}q_t1"], scalers["txt_mean"], scalers["txt_scale"])).to(device),
                "q_t2": torch.from_numpy(apply_domain_cue_scaler(d[f"{pref}q_t2"], scalers["txt_mean"], scalers["txt_scale"])).to(device),
                "cf": torch.from_numpy(d[cf_key].astype(np.float32)).to(device),
                "y": torch.from_numpy(d[f"{pref}y"].astype(np.float32)).to(device),
            }

        @torch.inference_mode()
        def _eval_t(m: NAMPMv2, td: Dict[str, torch.Tensor], th: float = 0.50) -> Dict[str, Any]:
            m.eval()
            o = m(td["e_i1"], td["e_i2"], td["e_t1"], td["e_t2"], td["q_i1"], td["q_i2"], td["q_t1"], td["q_t2"], td["cf"])
            probs = o["prob"].cpu().numpy()
            y = td["y"].cpu().numpy().astype(int)
            preds = (probs >= th).astype(int)
            auc = float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else 1.0
            f1 = float(f1_score(y, preds, zero_division=0))
            loss = float(F.binary_cross_entropy_with_logits(o["logit"], td["y"]).item())
            return {"auc": round(auc, 4), "f1": round(f1, 4), "loss": round(loss, 4), "raw_logits": o["raw_logit"], "probs": probs}

        t0_hold = _scale_dict(rep_src, pref="hold_")
        tnew_eval_t = _scale_dict(eval_holdout_new) if eval_holdout_new is not None else _scale_dict(t_new)

        # Save snapshot of old weights (for EWC L2 anchor + safe rollback if gate fails!)
        old_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

        before_t0 = _eval_t(model, t0_hold, th=0.50)
        before_new = _eval_t(model, tnew_eval_t, th=0.50)

        # Build balanced Experience Replay + T_new training batch
        n_rep_avail = len(rep_src["rep_y"])
        n_rep_use = min(max_replay_samples, n_rep_avail, max(128, t_new["n"] * 4))
        rng = np.random.default_rng(int(time.time()) % 100000)
        r_idx = rng.choice(n_rep_avail, size=n_rep_use, replace=False)

        # Repeat T_new slightly so T_new gradients have ~40-50% share of each epoch against T0 replay!
        repeat_k = max(1, min(6, int(round((0.8 * n_rep_use) / max(1, t_new["n"])))))
        def _cat_field(k_new: str, k_rep: str) -> np.ndarray:
            arr_new = np.tile(t_new[k_new], (repeat_k,) + (1,) * (t_new[k_new].ndim - 1))
            return np.concatenate([arr_new, rep_src[k_rep][r_idx]], axis=0).astype(np.float32)

        mix_np = {
            "e_i1": _cat_field("e_i1", "rep_e_i1"),
            "e_i2": _cat_field("e_i2", "rep_e_i2"),
            "e_t1": _cat_field("e_t1", "rep_e_t1"),
            "e_t2": _cat_field("e_t2", "rep_e_t2"),
            "q_i1": _cat_field("q_i1", "rep_q_i1"),
            "q_i2": _cat_field("q_i2", "rep_q_i2"),
            "q_t1": _cat_field("q_t1", "rep_q_t1"),
            "q_t2": _cat_field("q_t2", "rep_q_t2"),
            "cf": _cat_field("cross_feats", "rep_cf"),
            "y": np.concatenate([np.tile(t_new["y"], repeat_k), rep_src["rep_y"][r_idx]], axis=0).astype(np.float32),
        }
        # Class-balance T_new minority class (up to 3x) so self-learning learns positives & hard negatives equally well
        y_new_arr = t_new["y"]
        n_pos_new = max(1, int((y_new_arr > 0.5).sum()))
        n_neg_new = max(1, int((y_new_arr <= 0.5).sum()))
        pos_boost = min(3.0, max(1.0, n_neg_new / float(n_pos_new)))
        neg_boost = min(3.0, max(1.0, n_pos_new / float(n_neg_new)))
        bal_w_new = np.where(y_new_arr > 0.5, t_new["weight"] * pos_boost, t_new["weight"] * neg_boost).astype(np.float32)

        mix_w = np.concatenate([np.tile(bal_w_new, repeat_k), np.ones((n_rep_use,), dtype=np.float32)], axis=0)
        mix_t = _scale_dict(mix_np)
        w_t = torch.from_numpy(mix_w).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        n_mix = len(mix_t["y"])

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_mix, device=device)
            for s in range(0, n_mix, 128):
                idx = perm[s : s + 128]
                o = model(
                    mix_t["e_i1"][idx], mix_t["e_i2"][idx], mix_t["e_t1"][idx], mix_t["e_t2"][idx],
                    mix_t["q_i1"][idx], mix_t["q_i2"][idx], mix_t["q_t1"][idx], mix_t["q_t2"][idx],
                    mix_t["cf"][idx],
                )
                y_b = mix_t["y"][idx]
                y_sm = y_b * 0.96 + 0.02
                loss_bce = (F.binary_cross_entropy_with_logits(o["raw_logit"], y_sm, reduction="none") * w_t[idx]).mean()
                # EWC-like L2 Anchor penalty preventing catastrophic forgetting of T0!
                anchor_pen = torch.tensor(0.0, device=device)
                for name, p in model.named_parameters():
                    if p.requires_grad and name in anchor_params:
                        anchor_pen = anchor_pen + ((p - anchor_params[name]) ** 2).mean()
                loss = loss_bce + anchor_lambda * anchor_pen

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

        # Recalibrate temperature on combined T0_holdout + T_new eval logits
        pre_cal_t0 = _eval_t(model, t0_hold, th=0.50)
        pre_cal_new = _eval_t(model, tnew_eval_t, th=0.50)
        cal_logits = torch.cat([pre_cal_t0["raw_logits"], pre_cal_new["raw_logits"]], dim=0)
        cal_y = torch.cat([t0_hold["y"], tnew_eval_t["y"]], dim=0)
        new_temp = fit_temperature_scaling(model, cal_logits, cal_y)

        after_t0 = _eval_t(model, t0_hold, th=0.50)
        after_new = _eval_t(model, tnew_eval_t, th=0.50)

        # Promotion Gate: zero catastrophic forgetting on T0 (AUC drop <= 0.015) AND T_new improves (F1 up or loss down)
        t0_safe = after_t0["auc"] >= (before_t0["auc"] - 0.015)
        tnew_improved = (after_new["f1"] >= before_new["f1"]) or (after_new["loss"] < before_new["loss"] - 0.01)
        promoted = bool(t0_safe and tnew_improved)

        n_human = sum(1 for s in t_new["sources"] if s == "human_feedback")
        n_pseudo = sum(1 for s in t_new["sources"] if s == "teacher_pseudo")
        ver_id = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        ckpt_file = self.versions_dir / f"{ver_id}.pt"

        if promoted:
            torch.save(
                {
                    "arch": "NAMPMv2",
                    "version_id": ver_id,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "threshold": 0.50,
                    "temperature": float(new_temp),
                    "scalers": scalers,
                    "t0_auc": after_t0["auc"],
                    "tnew_f1": after_new["f1"],
                },
                ckpt_file,
            )
            note = f"Promoted: T_new F1 {before_new['f1']:.3f} -> {after_new['f1']:.3f}, T0 AUC {before_t0['auc']:.3f} -> {after_t0['auc']:.3f}"
        else:
            # Roll back in-memory model weights cleanly!
            model.load_state_dict(old_state)
            ckpt_file = Path("")
            note = f"Rejected by regression gate (T0 safe={t0_safe}, T_new improved={tnew_improved})"

        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_id, checkpoint_path, parent_version, n_human_pairs, n_pseudo_pairs, n_replay_pairs,
                    t0_auc_before, t0_auc_after, tnew_f1_before, tnew_f1_after, temperature, threshold, promoted, notes, created_at
                ) VALUES (?, ?, '', ?, ?, ?, ?, ?, ?, ?, ?, 0.50, ?, ?, ?)
                """,
                (
                    ver_id, str(ckpt_file), n_human, n_pseudo, n_rep_use,
                    before_t0["auc"], after_t0["auc"], before_new["f1"], after_new["f1"],
                    float(new_temp), int(promoted), note, now,
                ),
            )

        return {
            "updated": promoted,
            "version_id": ver_id,
            "checkpoint_path": str(ckpt_file) if promoted else "",
            "n_human_pairs": n_human,
            "n_pseudo_pairs": n_pseudo,
            "n_replay_pairs": n_rep_use,
            "t0_before": {"auc": before_t0["auc"], "f1": before_t0["f1"], "loss": before_t0["loss"]},
            "t0_after": {"auc": after_t0["auc"], "f1": after_t0["f1"], "loss": after_t0["loss"]},
            "tnew_before": {"auc": before_new["auc"], "f1": before_new["f1"], "loss": before_new["loss"]},
            "tnew_after": {"auc": after_new["auc"], "f1": after_new["f1"], "loss": after_new["loss"]},
            "temperature": round(float(new_temp), 4),
            "elapsed_sec": round(time.perf_counter() - t0_time, 2),
            "notes": note,
        }

    def list_versions(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_versions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def rollback_version(self, model: NAMPMv2, version_id: str, device: str = "cpu") -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE version_id = ?", (version_id,)).fetchone()
        if row is None or not row["checkpoint_path"] or not Path(row["checkpoint_path"]).exists():
            raise ValueError(f"Version checkpoint {version_id} not available")
        ck = torch.load(row["checkpoint_path"], map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        return {"rolled_back_to": version_id, "temperature": ck.get("temperature", 1.0)}

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            n_items = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            n_human = conn.execute("SELECT COUNT(*) FROM labeled_pairs WHERE source = 'human_feedback'").fetchone()[0]
            n_pseudo = conn.execute("SELECT COUNT(*) FROM labeled_pairs WHERE source = 'teacher_pseudo'").fetchone()[0]
            n_pos = conn.execute("SELECT COUNT(*) FROM labeled_pairs WHERE label = 1").fetchone()[0]
            n_neg = conn.execute("SELECT COUNT(*) FROM labeled_pairs WHERE label = 0").fetchone()[0]
            n_pending = conn.execute("SELECT COUNT(*) FROM uncertain_queue WHERE status = 'pending'").fetchone()[0]
            n_versions = conn.execute("SELECT COUNT(*) FROM model_versions WHERE promoted = 1").fetchone()[0]
            n_total_runs = conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
            latest = conn.execute("SELECT version_id, notes, created_at FROM model_versions WHERE promoted = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
        return {
            "lake_items": int(n_items),
            "human_feedback_pairs": int(n_human),
            "teacher_pseudo_pairs": int(n_pseudo),
            "positive_pairs": int(n_pos),
            "negative_pairs": int(n_neg),
            "total_new_pairs": int(n_human + n_pseudo),
            "pending_uncertain_queue": int(n_pending),
            "promoted_versions": int(n_versions),
            "total_update_runs": int(n_total_runs),
            "latest_version": dict(latest) if latest else None,
        }

    # ------------------------------------------------------------------
    # 5. Timestamped Training Dataset Listing & Export (CSV / Full ZIP)
    # ------------------------------------------------------------------
    @staticmethod
    def _fmt_vn_timestamp(iso_str: str) -> str:
        s = (iso_str or "").strip()
        if not s:
            return ""
        try:
            dt = datetime.fromisoformat(s)
            return dt.strftime("%d/%m/%Y %H:%M:%S")
        except Exception:
            return s

    def list_labeled_pairs(self, limit: int = 200) -> List[Dict[str, Any]]:
        """List accumulated training pairs (newest first) with exact timestamps for UI & export."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT pair_id, title_a, title_b, ocr_a, ocr_b, label, source,
                       confidence, weight, domain, note, created_at
                FROM labeled_pairs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["created_at_vn"] = self._fmt_vn_timestamp(d.get("created_at", ""))
            out.append(d)
        return out

    def export_pairs_csv_bytes(self) -> bytes:
        """Export all accumulated training pairs with exact timestamps (Excel UTF-8 BOM CSV)."""
        rows = self.list_labeled_pairs(limit=100000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "STT",
            "Ngay_gio_them",
            "Thoi_gian_ISO",
            "Ma_cap",
            "San_pham_A",
            "San_pham_B",
            "Nhan_y",
            "Ket_luan",
            "Nguon_du_lieu",
            "Do_tin_cay",
            "Trong_so_hoc",
            "Mien_du_lieu",
            "Ghi_chu",
            "OCR_A",
            "OCR_B",
        ])
        for idx, r in enumerate(rows, start=1):
            src_lbl = "Người dùng dạy (Active Learning)" if r["source"] == "human_feedback" else "Tự học (Teacher Auto-Harvest)"
            writer.writerow([
                idx,
                r["created_at_vn"],
                r["created_at"],
                r["pair_id"],
                r["title_a"],
                r["title_b"],
                int(r["label"]),
                "Cùng sản phẩm" if int(r["label"]) == 1 else "Khác sản phẩm",
                src_lbl,
                f"{float(r['confidence'] or 0.0):.4f}",
                f"{float(r['weight'] or 1.0):.2f}",
                r["domain"] or "",
                r["note"] or "",
                r["ocr_a"] or "",
                r["ocr_b"] or "",
            ])
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    def export_items_csv_bytes(self) -> bytes:
        """Export all real marketplace items stored in Live Data Lake with exact timestamps."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT item_id, title, ocr_text, price, source, page_url, category,
                       variants_json, ood_score, created_at
                FROM items
                ORDER BY created_at DESC, rowid DESC
                """
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "STT",
            "Ngay_gio_them",
            "Thoi_gian_ISO",
            "Ma_SP",
            "San_TMDT",
            "Ten_san_pham",
            "Gia",
            "Diem_OOD",
            "Nhom_nguon",
            "Phan_loai_phat_hien",
            "OCR_bao_bi",
            "Link_shop",
        ])
        for idx, r in enumerate(rows, start=1):
            try:
                vars_txt = "; ".join(json.loads(r["variants_json"] or "[]"))
            except Exception:
                vars_txt = ""
            writer.writerow([
                idx,
                self._fmt_vn_timestamp(r["created_at"] or ""),
                r["created_at"] or "",
                r["item_id"],
                r["source"] or "",
                r["title"] or "",
                r["price"] or "",
                f"{float(r['ood_score'] or 0.0):.4f}",
                r["category"] or "",
                vars_txt,
                r["ocr_text"] or "",
                r["page_url"] or "",
            ])
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    def export_versions_csv_bytes(self) -> bytes:
        """Export chronological self-learning model evolution log with timestamps."""
        vers = self.list_versions(limit=500)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "STT",
            "Ngay_gio_cap_nhat",
            "Thoi_gian_ISO",
            "Phien_ban_mo_hinh",
            "Cap_nguoi_dung",
            "Cap_tu_hoc_Teacher",
            "Cap_Replay_T0",
            "T0_AUC_truoc",
            "T0_AUC_sau",
            "T_new_F1_truoc",
            "T_new_F1_sau",
            "Nhiet_do_T",
            "Trang_thai",
            "Ghi_chu",
        ])
        for idx, v in enumerate(vers, start=1):
            writer.writerow([
                idx,
                self._fmt_vn_timestamp(v.get("created_at", "")),
                v.get("created_at", ""),
                v["version_id"],
                v["n_human_pairs"],
                v["n_pseudo_pairs"],
                v["n_replay_pairs"],
                f"{float(v['t0_auc_before']):.4f}",
                f"{float(v['t0_auc_after']):.4f}",
                f"{float(v['tnew_f1_before']):.4f}",
                f"{float(v['tnew_f1_after']):.4f}",
                f"{float(v['temperature']):.4f}",
                "Đã phê duyệt (Nâng cấp)" if v["promoted"] else "Từ chối (Regression Gate)",
                v.get("notes", ""),
            ])
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

    def export_full_bundle_zip_bytes(self, model_version: str = "M8_NAM_PM_v2") -> bytes:
        """Package pairs CSV, Live Lake items CSV, evolution CSV, JSON summary, AND lossless SQLite sync snapshot into 1 ZIP."""
        buf = io.BytesIO()
        ts_now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        summary = {
            "exported_at": ts_now,
            "exported_at_iso": datetime.now().isoformat(timespec="seconds"),
            "active_model_version": model_version,
            "stats": self.get_stats(),
        }
        # Create a clean, consistent SQLite backup snapshot in a temp file for lossless cross-machine merging
        tmp_path = None
        db_bytes = b""
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=".db")
            os.close(fd)
            with self._connect() as src_conn:
                dst_conn = sqlite3.connect(tmp_path)
                try:
                    src_conn.backup(dst_conn)
                finally:
                    dst_conn.close()
            db_bytes = Path(tmp_path).read_bytes()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("01_tap_huan_luyen_cap_co_ngay_gio.csv", self.export_pairs_csv_bytes())
            zf.writestr("02_kho_san_pham_live_lake_co_ngay_gio.csv", self.export_items_csv_bytes())
            zf.writestr("03_lich_su_vong_lap_tu_hoc.csv", self.export_versions_csv_bytes())
            zf.writestr("04_tom_tat_tien_hoa_mo_hinh.json", json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"))
            if db_bytes:
                zf.writestr("05_live_lake_sync.db", db_bytes)
        return buf.getvalue()

    def merge_from_sqlite_bytes(self, db_bytes: bytes) -> Dict[str, Any]:
        """Losslessly merge another teammate's SQLite LiveDataLake into this machine (dedup + preserve timestamps & GPU vectors)."""
        tmp_path = None
        items_added = items_skipped = 0
        pairs_added = pairs_updated = pairs_skipped = 0
        queue_added = 0

        try:
            fd, tmp_path = tempfile.mkstemp(suffix=".db")
            os.close(fd)
            Path(tmp_path).write_bytes(db_bytes)

            ext_conn = sqlite3.connect(tmp_path)
            ext_conn.row_factory = sqlite3.Row
            try:
                ext_tables = {r[0] for r in ext_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                ext_items = ext_conn.execute("SELECT * FROM items").fetchall() if "items" in ext_tables else []
                ext_pairs = ext_conn.execute("SELECT * FROM labeled_pairs").fetchall() if "labeled_pairs" in ext_tables else []
                ext_queue = ext_conn.execute("SELECT * FROM uncertain_queue WHERE status = 'pending'").fetchall() if "uncertain_queue" in ext_tables else []
            finally:
                ext_conn.close()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        with self._connect() as conn:
            # 1. Merge items (dedup by dedup_key, preserve original created_at & embeddings!)
            for r in ext_items:
                dkey = r["dedup_key"]
                exists = conn.execute("SELECT item_id FROM items WHERE dedup_key = ?", (dkey,)).fetchone()
                if exists is not None:
                    items_skipped += 1
                    continue
                new_id = r["item_id"]
                if conn.execute("SELECT 1 FROM items WHERE item_id = ?", (new_id,)).fetchone():
                    new_id = f"sync_{uuid.uuid4().hex[:8]}"
                conn.execute(
                    """
                    INSERT INTO items (
                        item_id, dedup_key, title, ocr_text, price, source, page_url, category,
                        variants_json, image_path, image_url, ood_score, emb_img, emb_txt, q_img, q_txt, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id, dkey, r["title"], r["ocr_text"], r["price"], r["source"],
                        r["page_url"], r["category"], r["variants_json"], "",
                        r["image_url"], r["ood_score"], r["emb_img"], r["emb_txt"],
                        r["q_img"], r["q_txt"], r["created_at"],
                    ),
                )
                items_added += 1

            # 2. Merge labeled_pairs (dedup by pair_key; human_feedback upgrades teacher_pseudo!)
            for r in ext_pairs:
                pkey = r["pair_key"]
                existing = conn.execute("SELECT pair_id, source FROM labeled_pairs WHERE pair_key = ?", (pkey,)).fetchone()
                if existing is not None:
                    if existing["source"] != "human_feedback" and r["source"] == "human_feedback":
                        conn.execute(
                            """
                            UPDATE labeled_pairs
                            SET label = ?, source = ?, confidence = ?, weight = ?, note = ?, feat_blob = ?, created_at = ?
                            WHERE pair_id = ?
                            """,
                            (r["label"], r["source"], r["confidence"], r["weight"], r["note"], r["feat_blob"], r["created_at"], existing["pair_id"]),
                        )
                        pairs_updated += 1
                    else:
                        pairs_skipped += 1
                    continue
                new_pid = r["pair_id"]
                if conn.execute("SELECT 1 FROM labeled_pairs WHERE pair_id = ?", (new_pid,)).fetchone():
                    new_pid = f"lp_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO labeled_pairs (
                        pair_id, pair_key, title_a, title_b, ocr_a, ocr_b, label, source,
                        confidence, weight, domain, note, feat_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_pid, pkey, r["title_a"], r["title_b"], r["ocr_a"], r["ocr_b"],
                        r["label"], r["source"], r["confidence"], r["weight"],
                        r["domain"], r["note"], r["feat_blob"], r["created_at"],
                    ),
                )
                pairs_added += 1

            # 3. Merge pending uncertain_queue pairs
            for r in ext_queue:
                pkey = r["pair_key"]
                if conn.execute("SELECT 1 FROM labeled_pairs WHERE pair_key = ? AND source = 'human_feedback'", (pkey,)).fetchone():
                    continue
                if conn.execute("SELECT 1 FROM uncertain_queue WHERE pair_key = ?", (pkey,)).fetchone():
                    continue
                new_qid = f"q_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO uncertain_queue (
                        queue_id, pair_key, title_a, title_b, ocr_a, ocr_b, img_a_url, img_b_url,
                        pred_prob, uncertainty, ood_score, disagreement, domain, status, feat_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                    """,
                    (
                        new_qid, pkey, r["title_a"], r["title_b"], r["ocr_a"], r["ocr_b"],
                        r["img_a_url"], r["img_b_url"], r["pred_prob"], r["uncertainty"],
                        r["ood_score"], r["disagreement"], r["domain"], r["feat_blob"], r["created_at"],
                    ),
                )
                queue_added += 1

        return {
            "mode": "sqlite_lossless_sync",
            "items_added": items_added,
            "items_skipped": items_skipped,
            "pairs_added": pairs_added,
            "pairs_updated": pairs_updated,
            "pairs_skipped": pairs_skipped,
            "queue_added": queue_added,
        }
