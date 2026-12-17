"""Full Training, Ablation, Noise Stress-Testing, Bootstrap CI & Error Analysis Pipeline.

Follows strict ML best practices:
  - Strict featurization ordering (TF-IDF, scalers, and decision thresholds fit ONLY on train/val)
  - Fixed identical item-disjoint train/val/test splits across all models
  - Bootstrap 95% confidence intervals (N=1000 resamples) for statistical significance
  - Slice-based error analysis across pair hardness and product categories
  - Operational trade-offs (parameter count, training time, inference latency)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import hstack
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.config import (
    BATCH_SIZE,
    CACHE_DIR,
    CHECKPOINT_DIR,
    DATA_DIR,
    EMBED_DIM,
    EPOCHS,
    LABEL_NOISE_LEVELS,
    LR,
    NOISE_LEVELS,
    RESULTS_DIR,
    SEED,
    WEIGHT_DECAY,
)
from src.models import NAMPM, NaiveMultimodalMatcher, NoiseRobustLoss, UnimodalMatcher
from src.noise_engine import inject_label_noise


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Feature Bank Loader & Dataset
# ---------------------------------------------------------------------------
class SplitBank:
    """In-memory view of a cached split (.npz) with fast pair indexing."""

    def __init__(self, split_name: str):
        path = CACHE_DIR / f"{split_name}_features.npz"
        raw = np.load(path)
        self.left_img_idx = raw["left_img_idx"]
        self.right_img_idx = raw["right_img_idx"]
        self.left_txt_idx = raw["left_txt_idx"]
        self.right_txt_idx = raw["right_txt_idx"]
        self.labels = raw["labels"].astype(np.float32)

        self.img_emb: Dict[str, np.ndarray] = {}
        self.img_cue: Dict[str, np.ndarray] = {}
        self.txt_emb: Dict[str, np.ndarray] = {}
        self.txt_cue: Dict[str, np.ndarray] = {}

        for k in raw.files:
            if k.startswith("img_emb_"):
                self.img_emb[k.replace("img_emb_", "")] = raw[k].astype(np.float32)
            elif k.startswith("img_cue_"):
                self.img_cue[k.replace("img_cue_", "")] = raw[k].astype(np.float32)
            elif k.startswith("txt_emb_"):
                self.txt_emb[k.replace("txt_emb_", "")] = raw[k].astype(np.float32)
            elif k.startswith("txt_cue_"):
                self.txt_cue[k.replace("txt_cue_", "")] = raw[k].astype(np.float32)

        self.n_pairs = len(self.labels)


def fit_cue_scalers(train_bank: SplitBank) -> Tuple[StandardScaler, StandardScaler]:
    """Fit cue scalers strictly on training split only."""
    img_cues_train = np.concatenate([train_bank.img_cue["clean"], train_bank.img_cue["mixed"]], axis=0)
    txt_cues_train = np.concatenate([train_bank.txt_cue["clean"], train_bank.txt_cue["mixed"]], axis=0)
    img_scaler = StandardScaler().fit(img_cues_train)
    txt_scaler = StandardScaler().fit(txt_cues_train)
    return img_scaler, txt_scaler


def apply_cue_scalers(bank: SplitBank, img_scaler: StandardScaler, txt_scaler: StandardScaler) -> None:
    for m in list(bank.img_cue.keys()):
        bank.img_cue[m] = img_scaler.transform(bank.img_cue[m]).astype(np.float32)
    for m in list(bank.txt_cue.keys()):
        bank.txt_cue[m] = txt_scaler.transform(bank.txt_cue[m]).astype(np.float32)


def build_pair_tensors(
    bank: SplitBank,
    img_noise_rate: float = 0.0,
    txt_noise_rate: float = 0.0,
    img_mode: str = "mixed",
    txt_mode: str = "mixed",
    seed: int = SEED,
    dual_exclusive: bool = False,
) -> Dict[str, np.ndarray]:
    """Assemble pair-level tensors under controlled real image/text corruption rates.

    When a pair is selected for image corruption, one randomly chosen side (left or right)
    uses the genuinely corrupted CLIP embedding & quality cues (matching real marketplace
    asymmetry where one seller posts a noisy photo while the catalog reference is clean).
    """
    rng = np.random.default_rng(seed)
    n = bank.n_pairs

    li, ri = bank.left_img_idx, bank.right_img_idx
    lt, rt = bank.left_txt_idx, bank.right_txt_idx

    e_i1 = bank.img_emb["clean"][li].copy()
    e_i2 = bank.img_emb["clean"][ri].copy()
    q_i1 = bank.img_cue["clean"][li].copy()
    q_i2 = bank.img_cue["clean"][ri].copy()

    e_t1 = bank.txt_emb["clean"][lt].copy()
    e_t2 = bank.txt_emb["clean"][rt].copy()
    q_t1 = bank.txt_cue["clean"][lt].copy()
    q_t2 = bank.txt_cue["clean"][rt].copy()

    if dual_exclusive:
        # Realistic e-commerce mixed noise: p fraction of pairs have either image or text noise
        total_rate = max(img_noise_rate, txt_noise_rate)
        roll = rng.random(n)
        img_mask = roll < (total_rate * 0.5)
        txt_mask = (roll >= (total_rate * 0.5)) & (roll < total_rate)
    else:
        img_mask = rng.random(n) < img_noise_rate if img_noise_rate > 0 else np.zeros(n, dtype=bool)
        txt_mask = rng.random(n) < txt_noise_rate if txt_noise_rate > 0 else np.zeros(n, dtype=bool)

    if img_mask.any():
        side = rng.random(n) < 0.5
        m_left = img_mask & side
        m_right = img_mask & (~side)
        e_i1[m_left] = bank.img_emb[img_mode][li[m_left]]
        q_i1[m_left] = bank.img_cue[img_mode][li[m_left]]
        e_i2[m_right] = bank.img_emb[img_mode][ri[m_right]]
        q_i2[m_right] = bank.img_cue[img_mode][ri[m_right]]

    if txt_mask.any():
        side = rng.random(n) < 0.5
        m_left = txt_mask & side
        m_right = txt_mask & (~side)
        e_t1[m_left] = bank.txt_emb[txt_mode][lt[m_left]]
        q_t1[m_left] = bank.txt_cue[txt_mode][lt[m_left]]
        e_t2[m_right] = bank.txt_emb[txt_mode][rt[m_right]]
        q_t2[m_right] = bank.txt_cue[txt_mode][rt[m_right]]

    return {
        "e_i1": e_i1,
        "e_i2": e_i2,
        "e_t1": e_t1,
        "e_t2": e_t2,
        "q_i1": q_i1,
        "q_i2": q_i2,
        "q_t1": q_t1,
        "q_t2": q_t2,
        "y": bank.labels.copy(),
        "img_corrupted": img_mask,
        "txt_corrupted": txt_mask,
    }


class DynamicNoisyPairDataset(Dataset):
    """Training dataset that optionally applies dynamic real-corruption modality dropout."""

    def __init__(
        self,
        bank: SplitBank,
        labels: np.ndarray,
        noise_aug: bool = False,
        p_img_corrupt: float = 0.28,
        p_txt_corrupt: float = 0.28,
    ):
        self.bank = bank
        self.labels = labels.astype(np.float32)
        self.noise_aug = noise_aug
        self.p_img_corrupt = p_img_corrupt
        self.p_txt_corrupt = p_txt_corrupt

    def __len__(self) -> int:
        return self.bank.n_pairs

    def __getitem__(self, idx: int):
        li = self.bank.left_img_idx[idx]
        ri = self.bank.right_img_idx[idx]
        lt = self.bank.left_txt_idx[idx]
        rt = self.bank.right_txt_idx[idx]

        e_i1 = self.bank.img_emb["clean"][li]
        e_i2 = self.bank.img_emb["clean"][ri]
        q_i1 = self.bank.img_cue["clean"][li]
        q_i2 = self.bank.img_cue["clean"][ri]

        e_t1 = self.bank.txt_emb["clean"][lt]
        e_t2 = self.bank.txt_emb["clean"][rt]
        q_t1 = self.bank.txt_cue["clean"][lt]
        q_t2 = self.bank.txt_cue["clean"][rt]

        img_clean = 1.0
        txt_clean = 1.0

        if self.noise_aug:
            r = random.random()
            if r < self.p_img_corrupt:
                img_clean = 0.0
                if random.random() < 0.5:
                    e_i1 = self.bank.img_emb["mixed"][li]
                    q_i1 = self.bank.img_cue["mixed"][li]
                else:
                    e_i2 = self.bank.img_emb["mixed"][ri]
                    q_i2 = self.bank.img_cue["mixed"][ri]
            elif r < self.p_img_corrupt + self.p_txt_corrupt:
                txt_clean = 0.0
                if random.random() < 0.5:
                    e_t1 = self.bank.txt_emb["mixed"][lt]
                    q_t1 = self.bank.txt_cue["mixed"][lt]
                else:
                    e_t2 = self.bank.txt_emb["mixed"][rt]
                    q_t2 = self.bank.txt_cue["mixed"][rt]

        return (
            torch.from_numpy(e_i1),
            torch.from_numpy(e_i2),
            torch.from_numpy(e_t1),
            torch.from_numpy(e_t2),
            torch.from_numpy(q_i1),
            torch.from_numpy(q_i2),
            torch.from_numpy(q_t1),
            torch.from_numpy(q_t2),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(img_clean, dtype=torch.float32),
            torch.tensor(txt_clean, dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# Metrics & Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------
def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.25, 0.75, 51):
        preds = (probs >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 0,
    seed: int = SEED,
) -> Dict[str, float]:
    y_int = y_true.astype(int)
    preds = (probs >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_int, preds)),
        "precision": float(precision_score(y_int, preds, zero_division=0)),
        "recall": float(recall_score(y_int, preds, zero_division=0)),
        "f1": float(f1_score(y_int, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_int, probs)),
        "pr_auc": float(average_precision_score(y_int, probs)),
        "brier": float(brier_score_loss(y_int, probs)),
        "threshold": float(threshold),
    }

    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        n = len(y_int)
        f1_samples = np.empty(n_bootstrap, dtype=np.float64)
        auc_samples = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            yb = y_int[idx]
            pb = probs[idx]
            f1_samples[b] = f1_score(yb, (pb >= threshold).astype(int), zero_division=0)
            auc_samples[b] = roc_auc_score(yb, pb)
        metrics["f1_ci_low"] = float(np.percentile(f1_samples, 2.5))
        metrics["f1_ci_high"] = float(np.percentile(f1_samples, 97.5))
        metrics["auc_ci_low"] = float(np.percentile(auc_samples, 2.5))
        metrics["auc_ci_high"] = float(np.percentile(auc_samples, 97.5))

    return metrics


# ---------------------------------------------------------------------------
# Classical ML Baseline: TF-IDF + Logistic Regression
# ---------------------------------------------------------------------------
def run_classical_tfidf_baseline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
) -> Dict:
    """Classical ML baseline (Strict Featurization Ordering: fit TF-IDF on train ONLY)."""
    t0 = time.time()
    corpus_train = pd.concat([df_train["left_text"], df_train["right_text"]], ignore_index=True).tolist()
    word_vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    char_vec = TfidfVectorizer(max_features=15000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    word_vec.fit(corpus_train)
    char_vec.fit(corpus_train)

    def _featurize(df: pd.DataFrame) -> np.ndarray:
        l_txt = df["left_text"].tolist()
        r_txt = df["right_text"].tolist()
        lw, rw = word_vec.transform(l_txt), word_vec.transform(r_txt)
        lc, rc = char_vec.transform(l_txt), char_vec.transform(r_txt)
        word_cos = np.asarray(lw.multiply(rw).sum(axis=1)).ravel()
        char_cos = np.asarray(lc.multiply(rc).sum(axis=1)).ravel()

        jacc = []
        len_ratio = []
        for a, b in zip(l_txt, r_txt):
            sa = set(a.lower().split())
            sb = set(b.lower().split())
            union = len(sa | sb)
            jacc.append(len(sa & sb) / union if union > 0 else 0.0)
            la, lb = max(1, len(a)), max(1, len(b))
            len_ratio.append(min(la, lb) / max(la, lb))
        return np.column_stack([word_cos, char_cos, jacc, len_ratio]).astype(np.float32)

    X_tr = _featurize(df_train)
    X_va = _featurize(df_val)
    X_te = _featurize(df_test)

    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    clf.fit(scaler.transform(X_tr), df_train["label"].to_numpy())
    train_sec = time.time() - t0

    val_probs = clf.predict_proba(scaler.transform(X_va))[:, 1]
    best_t = find_best_threshold(df_val["label"].to_numpy(), val_probs)

    t_inf = time.time()
    test_probs = clf.predict_proba(scaler.transform(X_te))[:, 1]
    latency_ms = (time.time() - t_inf) * 1000.0 / len(df_test)

    m = compute_metrics(df_test["label"].to_numpy(), test_probs, threshold=best_t, n_bootstrap=1000)
    m["train_seconds"] = round(train_sec, 2)
    m["inference_ms_per_pair"] = round(latency_ms, 5)
    m["num_params"] = int(clf.coef_.size + clf.intercept_.size)
    return {"metrics_clean": m, "test_probs_clean": test_probs, "threshold": best_t}


# ---------------------------------------------------------------------------
# Neural Model Trainer & Evaluator
# ---------------------------------------------------------------------------
@torch.inference_mode()
def predict_on_tensors(
    model: nn.Module,
    tensors: Dict[str, np.ndarray],
    device: str,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    model.eval()
    n = len(tensors["y"])
    probs_list, g_img_list, g_txt_list = [], [], []
    t0 = time.time()
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        out = model(
            torch.from_numpy(tensors["e_i1"][sl]).to(device),
            torch.from_numpy(tensors["e_i2"][sl]).to(device),
            torch.from_numpy(tensors["e_t1"][sl]).to(device),
            torch.from_numpy(tensors["e_t2"][sl]).to(device),
            torch.from_numpy(tensors["q_i1"][sl]).to(device),
            torch.from_numpy(tensors["q_i2"][sl]).to(device),
            torch.from_numpy(tensors["q_t1"][sl]).to(device),
            torch.from_numpy(tensors["q_t2"][sl]).to(device),
        )
        probs_list.append(torch.sigmoid(out["logit"]).cpu().numpy())
        g_img_list.append(out["g_img"].cpu().numpy())
        g_txt_list.append(out["g_txt"].cpu().numpy())
    elapsed = time.time() - t0
    return {
        "probs": np.concatenate(probs_list),
        "g_img": np.concatenate(g_img_list),
        "g_txt": np.concatenate(g_txt_list),
        "latency_ms_per_pair": (elapsed * 1000.0) / n,
    }


def train_neural_model(
    model: nn.Module,
    train_bank: SplitBank,
    val_tensors_clean: Dict[str, np.ndarray],
    val_tensors_mixed: Dict[str, np.ndarray],
    device: str,
    model_name: str,
    noise_aug: bool = False,
    use_robust_loss: bool = False,
    label_noise_rate: float = 0.0,
    epochs: int = EPOCHS,
    lr: float = LR,
    seed: int = SEED,
) -> Tuple[nn.Module, float, Dict]:
    set_seed(seed)
    model = model.to(device)
    train_labels, _ = inject_label_noise(train_bank.labels, label_noise_rate, seed=seed + 77)
    ds = DynamicNoisyPairDataset(train_bank, train_labels, noise_aug=noise_aug)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    robust_loss_fn = NoiseRobustLoss()

    best_val_score = -1.0
    best_state = None
    history = []

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in loader:
            e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2, y, img_clean, txt_clean = [
                b.to(device) for b in batch
            ]
            optimizer.zero_grad()
            out = model(e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2)
            if use_robust_loss:
                loss, _ = robust_loss_fn(
                    out,
                    y,
                    epoch=ep,
                    img_clean_mask=img_clean,
                    txt_clean_mask=txt_clean,
                )
            else:
                loss = F.binary_cross_entropy_with_logits(out["logit"], y)
                if "logit_img" in out and "logit_txt" in out:
                    aux_i = F.binary_cross_entropy_with_logits(out["logit_img"], y, reduction="none")
                    aux_t = F.binary_cross_entropy_with_logits(out["logit_txt"], y, reduction="none")
                    loss = loss + 0.15 * (
                        (aux_i * img_clean).sum() / (img_clean.sum() + 1e-6)
                        + (aux_t * txt_clean).sum() / (txt_clean.sum() + 1e-6)
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Model selection on validation set (for noise-adaptive models, evaluate average of clean & 30% mixed val)
        val_clean_out = predict_on_tensors(model, val_tensors_clean, device)
        val_clean_auc = roc_auc_score(val_tensors_clean["y"], val_clean_out["probs"])
        val_clean_f1 = f1_score(val_tensors_clean["y"], (val_clean_out["probs"] >= 0.5).astype(int))

        if noise_aug:
            val_mix_out = predict_on_tensors(model, val_tensors_mixed, device)
            val_mix_f1 = f1_score(val_tensors_mixed["y"], (val_mix_out["probs"] >= 0.5).astype(int))
            sel_score = 0.5 * val_clean_f1 + 0.5 * val_mix_f1
        else:
            val_mix_f1 = val_clean_f1
            sel_score = val_clean_f1

        history.append(
            {
                "epoch": ep + 1,
                "train_loss": round(ep_loss / max(1, n_batches), 5),
                "val_clean_f1": round(float(val_clean_f1), 4),
                "val_clean_auc": round(float(val_clean_auc), 4),
                "val_mixed_f1": round(float(val_mix_f1), 4),
            }
        )

        if sel_score > best_val_score:
            best_val_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Tune decision threshold on clean validation set ONLY
    val_out = predict_on_tensors(model, val_tensors_clean, device)
    best_thresh = find_best_threshold(val_tensors_clean["y"], val_out["probs"])

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"  [{model_name}] done in {train_seconds:.1f}s | params={n_params:,} | "
        f"best_val={best_val_score:.4f} | thresh={best_thresh:.2f}"
    )
    return model, best_thresh, {
        "train_seconds": round(train_seconds, 2),
        "num_params": int(n_params),
        "threshold": round(best_thresh, 3),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Main Experimental Suite
# ---------------------------------------------------------------------------
def run_all_experiments() -> Dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TrainEval] Running full experimental suite on {device}...")

    df_train = pd.read_parquet(DATA_DIR / "pairs_train.parquet")
    df_val = pd.read_parquet(DATA_DIR / "pairs_val.parquet")
    df_test = pd.read_parquet(DATA_DIR / "pairs_test.parquet")

    train_bank = SplitBank("train")
    val_bank = SplitBank("val")
    test_bank = SplitBank("test")

    # Strict featurization ordering: fit cue scalers on train ONLY
    img_scaler, txt_scaler = fit_cue_scalers(train_bank)
    apply_cue_scalers(train_bank, img_scaler, txt_scaler)
    apply_cue_scalers(val_bank, img_scaler, txt_scaler)
    apply_cue_scalers(test_bank, img_scaler, txt_scaler)

    # Save scaler stats for inference demo
    np.savez(
        CHECKPOINT_DIR / "cue_scalers.npz",
        img_mean=img_scaler.mean_,
        img_scale=img_scaler.scale_,
        txt_mean=txt_scaler.mean_,
        txt_scale=txt_scaler.scale_,
    )

    val_clean = build_pair_tensors(val_bank, 0.0, 0.0, seed=SEED)
    val_mixed = build_pair_tensors(val_bank, 0.35, 0.35, seed=SEED + 3, dual_exclusive=True)
    test_clean = build_pair_tensors(test_bank, 0.0, 0.0, seed=SEED + 9)

    # 1. Classical TF-IDF + LogReg baseline
    print("\n=== Experiment 1: Training Baselines & Ablation Models (Clean Labels) ===")
    tfidf_res = run_classical_tfidf_baseline(df_train, df_val, df_test)
    print(f"  [M1_TFIDF_LogReg] Clean Test F1={tfidf_res['metrics_clean']['f1']:.4f} | AUC={tfidf_res['metrics_clean']['roc_auc']:.4f}")

    # 2. Define neural model roster
    model_specs = [
        ("M2_Text_Only", lambda: UnimodalMatcher(EMBED_DIM, 256, modality="text"), False, False),
        ("M3_Image_Only", lambda: UnimodalMatcher(EMBED_DIM, 256, modality="image"), False, False),
        ("M4_Naive_Fusion", lambda: NaiveMultimodalMatcher(EMBED_DIM, 384), False, False),
        ("M4b_Naive_Fusion_NoiseAug", lambda: NaiveMultimodalMatcher(EMBED_DIM, 384), True, False),
        (
            "M5_Abl_GateOnly",
            lambda: NAMPM(EMBED_DIM, 6, 256, use_quality_cues=False, use_cross_bridge=False),
            False,
            False,
        ),
        (
            "M6_Abl_NAM_NoSCE",
            lambda: NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True),
            True,
            False,
        ),
        (
            "M7_NAM_PM_Full",
            lambda: NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True),
            True,
            True,
        ),
    ]

    trained_models: Dict[str, Tuple[nn.Module, float, Dict]] = {}
    clean_table_rows = []
    # Add M1 row
    m1_row = {"model": "M1_TFIDF_LogReg", **tfidf_res["metrics_clean"]}
    clean_table_rows.append(m1_row)

    clean_predictions: Dict[str, np.ndarray] = {"M1_TFIDF_LogReg": tfidf_res["test_probs_clean"]}

    for name, ctor, noise_aug, use_robust in model_specs:
        model, thresh, meta = train_neural_model(
            ctor(),
            train_bank,
            val_clean,
            val_mixed,
            device=device,
            model_name=name,
            noise_aug=noise_aug,
            use_robust_loss=use_robust,
            label_noise_rate=0.0,
        )
        trained_models[name] = (model, thresh, meta)
        # Save best checkpoint for key models
        if name in {"M4_Naive_Fusion", "M4b_Naive_Fusion_NoiseAug", "M7_NAM_PM_Full"}:
            torch.save(
                {"state_dict": model.state_dict(), "threshold": thresh, "meta": meta},
                CHECKPOINT_DIR / f"{name}.pt",
            )

        out = predict_on_tensors(model, test_clean, device)
        metrics = compute_metrics(test_clean["y"], out["probs"], threshold=thresh, n_bootstrap=1000)
        metrics["train_seconds"] = meta["train_seconds"]
        metrics["inference_ms_per_pair"] = round(out["latency_ms_per_pair"], 5)
        metrics["num_params"] = meta["num_params"]
        metrics["mean_g_img"] = round(float(out["g_img"].mean()), 4)
        metrics["mean_g_txt"] = round(float(out["g_txt"].mean()), 4)
        clean_table_rows.append({"model": name, **metrics})
        clean_predictions[name] = out["probs"]

    clean_df = pd.DataFrame(clean_table_rows)
    clean_df.to_csv(RESULTS_DIR / "clean_benchmark.csv", index=False)
    print("\n--- Clean Test Benchmark Summary ---")
    print(clean_df[["model", "f1", "f1_ci_low", "f1_ci_high", "roc_auc", "pr_auc", "brier"]].to_string(index=False))

    # 3. Experiment 2: Controlled Input Noise Stress-Testing (0%, 15%, 30%, 50%)
    print("\n=== Experiment 2: Controlled Input Noise Stress-Testing ===")
    stress_rows = []
    eval_model_names = [
        "M2_Text_Only",
        "M3_Image_Only",
        "M4_Naive_Fusion",
        "M4b_Naive_Fusion_NoiseAug",
        "M5_Abl_GateOnly",
        "M6_Abl_NAM_NoSCE",
        "M7_NAM_PM_Full",
    ]

    for scenario in ["image_noise", "text_noise", "mixed_dual_noise"]:
        for rate in NOISE_LEVELS:
            if scenario == "image_noise":
                t_pack = build_pair_tensors(test_bank, img_noise_rate=rate, txt_noise_rate=0.0, seed=SEED + 100)
            elif scenario == "text_noise":
                t_pack = build_pair_tensors(test_bank, img_noise_rate=0.0, txt_noise_rate=rate, seed=SEED + 200)
            else:
                t_pack = build_pair_tensors(
                    test_bank, img_noise_rate=rate, txt_noise_rate=rate, seed=SEED + 300, dual_exclusive=True
                )

            for mname in eval_model_names:
                model, thresh, _ = trained_models[mname]
                out = predict_on_tensors(model, t_pack, device)
                m = compute_metrics(t_pack["y"], out["probs"], threshold=thresh, n_bootstrap=0)
                stress_rows.append(
                    {
                        "scenario": scenario,
                        "noise_rate": rate,
                        "model": mname,
                        "f1": m["f1"],
                        "roc_auc": m["roc_auc"],
                        "pr_auc": m["pr_auc"],
                        "accuracy": m["accuracy"],
                        "mean_g_img": float(out["g_img"].mean()),
                        "mean_g_txt": float(out["g_txt"].mean()),
                    }
                )

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(RESULTS_DIR / "input_noise_stress_test.csv", index=False)

    # 4. Experiment 3: Fine-Grained Noise Type Breakdown (100% corrupted on target channel -> clear diagnostic!)
    # Evaluate both 50% mixed-rate and 100% single-channel corruption to inspect exact gate adaptation!
    print("\n=== Experiment 3: Per-Noise-Type Breakdown & Adaptive Gate Behavior ===")
    noise_type_rows = []
    specific_tests = [
        ("clean", 0.0, 0.0, "clean", "clean"),
        ("img_blur", 1.0, 0.0, "blur", "clean"),
        ("img_banner", 1.0, 0.0, "banner", "clean"),
        ("img_occlusion", 1.0, 0.0, "occlusion", "clean"),
        ("img_missing", 1.0, 0.0, "missing", "clean"),
        ("txt_drop", 0.0, 1.0, "clean", "drop"),
        ("txt_typo", 0.0, 1.0, "clean", "typo"),
        ("txt_spam", 0.0, 1.0, "clean", "spam"),
        ("txt_missing", 0.0, 1.0, "clean", "missing"),
    ]
    focus_models = ["M2_Text_Only", "M3_Image_Only", "M4_Naive_Fusion", "M4b_Naive_Fusion_NoiseAug", "M7_NAM_PM_Full"]
    for ntype, ir, tr, imode, tmode in specific_tests:
        t_pack = build_pair_tensors(test_bank, ir, tr, img_mode=imode, txt_mode=tmode, seed=SEED + 400)
        for mname in focus_models:
            model, thresh, _ = trained_models[mname]
            out = predict_on_tensors(model, t_pack, device)
            m = compute_metrics(t_pack["y"], out["probs"], threshold=thresh, n_bootstrap=0)
            noise_type_rows.append(
                {
                    "noise_type": ntype,
                    "model": mname,
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "mean_g_img": float(out["g_img"].mean()),
                    "mean_g_txt": float(out["g_txt"].mean()),
                }
            )
    noise_type_df = pd.DataFrame(noise_type_rows)
    noise_type_df.to_csv(RESULTS_DIR / "noise_type_breakdown.csv", index=False)
    print(
        noise_type_df[noise_type_df["model"] == "M7_NAM_PM_Full"][
            ["noise_type", "f1", "roc_auc", "mean_g_img", "mean_g_txt"]
        ].to_string(index=False)
    )

    # 5. Experiment 4: Training Label Noise Stress-Test (0%, 10%, 20%, 30%)
    print("\n=== Experiment 4: Training Label Noise Robustness (0% -> 30%) ===")
    label_noise_rows = []
    ln_specs = [
        ("M4_Naive_Fusion_BCE", lambda: NaiveMultimodalMatcher(EMBED_DIM, 384), False, False),
        ("M6_NAM_PM_BCE_Only", lambda: NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True), True, False),
        ("M7_NAM_PM_Full_SCE", lambda: NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True), True, True),
    ]
    test_30mix = build_pair_tensors(test_bank, 0.30, 0.30, seed=SEED + 300, dual_exclusive=True)

    for ln_rate in LABEL_NOISE_LEVELS:
        print(f"  -- Label Noise Rate = {int(ln_rate * 100)}% --")
        for lname, ctor, n_aug, use_rob in ln_specs:
            mdl, th, _ = train_neural_model(
                ctor(),
                train_bank,
                val_clean,
                val_mixed,
                device=device,
                model_name=f"{lname}_ln{int(ln_rate*100)}",
                noise_aug=n_aug,
                use_robust_loss=use_rob,
                label_noise_rate=ln_rate,
                seed=SEED + int(ln_rate * 100),
            )
            out_c = predict_on_tensors(mdl, test_clean, device)
            out_m = predict_on_tensors(mdl, test_30mix, device)
            mc = compute_metrics(test_clean["y"], out_c["probs"], threshold=th, n_bootstrap=500)
            mm = compute_metrics(test_30mix["y"], out_m["probs"], threshold=th, n_bootstrap=0)
            label_noise_rows.append(
                {
                    "label_noise_rate": ln_rate,
                    "model": lname,
                    "clean_test_f1": mc["f1"],
                    "clean_test_f1_ci_low": mc["f1_ci_low"],
                    "clean_test_f1_ci_high": mc["f1_ci_high"],
                    "clean_test_auc": mc["roc_auc"],
                    "mixed30_test_f1": mm["f1"],
                    "mixed30_test_auc": mm["roc_auc"],
                }
            )
    ln_df = pd.DataFrame(label_noise_rows)
    ln_df.to_csv(RESULTS_DIR / "label_noise_stress_test.csv", index=False)
    print(ln_df[["label_noise_rate", "model", "clean_test_f1", "mixed30_test_f1"]].to_string(index=False))

    # 6. Experiment 5: Slice-Based Error Analysis (Hardness & Top Product Types), Confusion Matrices, Calibration
    print("\n=== Experiment 5: Slice-Based Error Analysis & Calibration ===")
    naive_model, naive_th, _ = trained_models["M4_Naive_Fusion"]
    nampm_model, nampm_th, _ = trained_models["M7_NAM_PM_Full"]

    out_naive_clean = predict_on_tensors(naive_model, test_clean, device)
    out_nampm_clean = predict_on_tensors(nampm_model, test_clean, device)
    out_naive_30 = predict_on_tensors(naive_model, test_30mix, device)
    out_nampm_30 = predict_on_tensors(nampm_model, test_30mix, device)

    # Slice by hardness
    hardness_rows = []
    for cond_name, out_n, out_p in [
        ("clean", out_naive_clean, out_nampm_clean),
        ("mixed_30pct", out_naive_30, out_nampm_30),
    ]:
        for h_val in ["same_listing", "same_type_same_brand", "same_type", "random"]:
            mask = (df_test["hardness"] == h_val).to_numpy()
            y_s = test_clean["y"][mask].astype(int)
            p_n = (out_n["probs"][mask] >= naive_th).astype(int)
            p_p = (out_p["probs"][mask] >= nampm_th).astype(int)
            acc_n = float((p_n == y_s).mean())
            acc_p = float((p_p == y_s).mean())
            hardness_rows.append(
                {
                    "condition": cond_name,
                    "hardness": h_val,
                    "count": int(mask.sum()),
                    "naive_acc": acc_n,
                    "nampm_acc": acc_p,
                    "gain": acc_p - acc_n,
                }
            )
    pd.DataFrame(hardness_rows).to_csv(RESULTS_DIR / "slice_hardness_analysis.csv", index=False)

    # Slice by Top 8 product types (30% mixed noise)
    top8_types = df_test["product_type"].value_counts().head(8).index.tolist()
    ptype_rows = []
    for pt in top8_types:
        mask = (df_test["product_type"] == pt).to_numpy()
        y_s = test_clean["y"][mask].astype(int)
        f1_n = f1_score(y_s, (out_naive_30["probs"][mask] >= naive_th).astype(int), zero_division=0)
        f1_p = f1_score(y_s, (out_nampm_30["probs"][mask] >= nampm_th).astype(int), zero_division=0)
        ptype_rows.append(
            {
                "product_type": pt,
                "count": int(mask.sum()),
                "naive_f1_30mix": float(f1_n),
                "nampm_f1_30mix": float(f1_p),
                "gain": float(f1_p - f1_n),
            }
        )
    pd.DataFrame(ptype_rows).to_csv(RESULTS_DIR / "slice_product_type_analysis.csv", index=False)

    # Confusion matrices & calibration curves
    cm_data = {
        "naive_clean": confusion_matrix(test_clean["y"].astype(int), (out_naive_clean["probs"] >= naive_th).astype(int)).tolist(),
        "nampm_clean": confusion_matrix(test_clean["y"].astype(int), (out_nampm_clean["probs"] >= nampm_th).astype(int)).tolist(),
        "naive_30mix": confusion_matrix(test_30mix["y"].astype(int), (out_naive_30["probs"] >= naive_th).astype(int)).tolist(),
        "nampm_30mix": confusion_matrix(test_30mix["y"].astype(int), (out_nampm_30["probs"] >= nampm_th).astype(int)).tolist(),
    }
    cal_data = {}
    for label_k, probs_arr in [
        ("M2_Text_Only", clean_predictions["M2_Text_Only"]),
        ("M3_Image_Only", clean_predictions["M3_Image_Only"]),
        ("M4_Naive_Fusion", out_naive_30["probs"]),
        ("M7_NAM_PM_Full", out_nampm_30["probs"]),
    ]:
        frac_pos, mean_pred = calibration_curve(test_clean["y"].astype(int), probs_arr, n_bins=10, strategy="uniform")
        cal_data[label_k] = {"frac_pos": frac_pos.tolist(), "mean_pred": mean_pred.tolist()}

    # 7. Experiment 6: Qualitative Case Studies (from first 400 test pairs whose images are saved on disk)
    print("\n=== Experiment 6: Selecting Qualitative Case Studies ===")
    # Evaluate banner-corrupted and text-spam-corrupted views on first 400 test pairs
    t_banner = build_pair_tensors(test_bank, 1.0, 0.0, img_mode="banner", txt_mode="clean", seed=SEED + 501)
    t_txtmiss = build_pair_tensors(test_bank, 0.0, 1.0, img_mode="clean", txt_mode="spam", seed=SEED + 502)

    out_n_ban = predict_on_tensors(naive_model, t_banner, device)
    out_p_ban = predict_on_tensors(nampm_model, t_banner, device)
    out_n_txt = predict_on_tensors(naive_model, t_txtmiss, device)
    out_p_txt = predict_on_tensors(nampm_model, t_txtmiss, device)

    cases = []

    def _pack_case(case_type: str, idx: int, prob_naive: float, prob_nampm: float, g_img: float, g_txt: float, note: str):
        r = df_test.iloc[idx]
        return {
            "case_type": case_type,
            "pair_index": int(idx),
            "left_item_id": str(r["left_item_id"]),
            "left_image_id": str(r["left_image_id"]),
            "right_item_id": str(r["right_item_id"]),
            "right_image_id": str(r["right_image_id"]),
            "left_text": str(r["left_text"]),
            "right_text": str(r["right_text"]),
            "product_type": str(r["product_type"]),
            "hardness": str(r["hardness"]),
            "true_label": int(r["label"]),
            "naive_prob": round(float(prob_naive), 4),
            "naive_pred": int(prob_naive >= naive_th),
            "nampm_prob": round(float(prob_nampm), 4),
            "nampm_pred": int(prob_nampm >= nampm_th),
            "g_img": round(float(g_img), 4),
            "g_txt": round(float(g_txt), 4),
            "note": note,
        }

    # Case 1: Image banner noise -> Naive wrong, NAM-PM right with high g_txt
    cand1 = [
        i
        for i in range(400)
        if int(out_n_ban["probs"][i] >= naive_th) != int(df_test.iloc[i]["label"])
        and int(out_p_ban["probs"][i] >= nampm_th) == int(df_test.iloc[i]["label"])
        and out_p_ban["g_txt"][i] > 0.65
    ]
    if not cand1:
        cand1 = [
            i
            for i in range(400)
            if int(out_p_ban["probs"][i] >= nampm_th) == int(df_test.iloc[i]["label"])
            and out_p_ban["g_txt"][i] > 0.60
        ]
    if cand1:
        best1 = max(cand1, key=lambda i: abs(out_p_ban["probs"][i] - out_n_ban["probs"][i]))
        cases.append(
            _pack_case(
                "image_banner_recovery",
                best1,
                out_n_ban["probs"][best1],
                out_p_ban["probs"][best1],
                out_p_ban["g_img"][best1],
                out_p_ban["g_txt"][best1],
                "Ảnh sản phẩm bị che bởi banner khuyến mãi; NAM-PM tự hạ trọng số nhánh ảnh và dựa vào văn bản để dự đoán đúng.",
            )
        )

    # Case 2: Text spam/noise -> Naive wrong, NAM-PM right with high g_img
    cand2 = [
        i
        for i in range(400)
        if int(out_n_txt["probs"][i] >= naive_th) != int(df_test.iloc[i]["label"])
        and int(out_p_txt["probs"][i] >= nampm_th) == int(df_test.iloc[i]["label"])
        and out_p_txt["g_img"][i] > 0.65
    ]
    if not cand2:
        cand2 = [
            i
            for i in range(400)
            if int(out_p_txt["probs"][i] >= nampm_th) == int(df_test.iloc[i]["label"])
            and out_p_txt["g_img"][i] > 0.60
        ]
    if cand2:
        best2 = max(cand2, key=lambda i: abs(out_p_txt["probs"][i] - out_n_txt["probs"][i]))
        cases.append(
            _pack_case(
                "text_spam_recovery",
                best2,
                out_n_txt["probs"][best2],
                out_p_txt["probs"][best2],
                out_p_txt["g_img"][best2],
                out_p_txt["g_txt"][best2],
                "Tiêu đề bị nhồi từ khóa spam TMĐT; NAM-PM tự tăng trọng số nhánh ảnh và dự đoán chính xác.",
            )
        )

    # Case 3: Hard negative (same_type_same_brand) -> NAM-PM rejects correctly
    cand3 = [
        i
        for i in range(400)
        if df_test.iloc[i]["hardness"] == "same_type_same_brand"
        and int(out_p_ban["probs"][i] < nampm_th)
        and int(out_n_clean := (out_naive_clean["probs"][i] >= naive_th)) == 1
    ]
    if not cand3:
        cand3 = [
            i
            for i in range(400)
            if df_test.iloc[i]["hardness"] == "same_type_same_brand"
            and int(out_nampm_clean["probs"][i] < nampm_th)
        ]
    if cand3:
        best3 = max(cand3, key=lambda i: out_naive_clean["probs"][i] - out_nampm_clean["probs"][i])
        cases.append(
            _pack_case(
                "hard_negative_discrimination",
                best3,
                out_naive_clean["probs"][best3],
                out_nampm_clean["probs"][best3],
                out_nampm_clean["g_img"][best3],
                out_nampm_clean["g_txt"][best3],
                "Cặp phủ định khó (cùng thương hiệu, cùng loại sản phẩm); NAM-PM phân biệt đúng nhờ kết hợp cả hai phương thức.",
            )
        )

    # Case 4: Honest Failure Mode (both fail on clean/hard pair)
    cand4 = [
        i
        for i in range(400)
        if int(out_nampm_clean["probs"][i] >= nampm_th) != int(df_test.iloc[i]["label"])
    ]
    if cand4:
        best4 = cand4[0]
        cases.append(
            _pack_case(
                "failure_mode_analysis",
                best4,
                out_naive_clean["probs"][best4],
                out_nampm_clean["probs"][best4],
                out_nampm_clean["g_img"][best4],
                out_nampm_clean["g_txt"][best4],
                "Trường hợp lỗi điển hình: góc chụp khác biệt lớn hoặc biến thể gần giống hệt nhau gây nhầm lẫn cho cả hai mô hình.",
            )
        )

    summary_payload = {
        "device": device,
        "training_histories": {
            "M4_Naive_Fusion": trained_models["M4_Naive_Fusion"][2]["history"],
            "M7_NAM_PM_Full": trained_models["M7_NAM_PM_Full"][2]["history"],
        },
        "confusion_matrices": cm_data,
        "calibration_curves": cal_data,
        "case_studies": cases,
    }
    with open(RESULTS_DIR / "experiment_details.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[TrainEval] ALL EXPERIMENTS COMPLETED! Saved results to {RESULTS_DIR}")
    return summary_payload


if __name__ == "__main__":
    run_all_experiments()
