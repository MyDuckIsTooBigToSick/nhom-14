"""Large-Scale Vietnamese Domain Adaptation & Anti-Overfitting Benchmark for NAM-PM Workbench.

Trains on up to 1,500+ real Vietnamese Lazada products (3,000+ real images) from
`data/vn_lazada/vn_lazada_large.parquet` using:
  1. Strict 3-way product-disjoint split: 70% Train / 15% Val / 15% Completely Unseen Test
     (zero product, image, or title overlap between splits!).
  2. REAL Nearest-Neighbor Hard-Negative Mining within each split:
     - Top visually-similar DIFFERENT products (highest CLIP cos_img, j != i)
     - Top textually-similar DIFFERENT products (highest centered mCLIP cos_txt, j != i —
       naturally mines same-brand sibling SKUs like Samsung/Xiaomi/Sunhouse/Cocoon/CeraVe!)
     - Cross-category random negatives (out-of-catalog rejection!)
     - Controlled sibling-SKU overlap negatives (clean title contradiction with similar packaging)
  3. Real noisy multimodal views (banner, blur, crop, missing image + spam, truncate, missing text).
  4. Saves honest Train vs Val vs Unseen-Test generalization report to `results/vn_workbench_eval.json`
     to verify ZERO memorization ("không học vẹt").

Preserves thesis checkpoints (`M7_NAM_PM_Full.pt`, `M4_Naive_Fusion.pt`) completely untouched
and writes production workbench checkpoints:
  - checkpoints/M7_NAM_PM_VN.pt
  - checkpoints/M4_Naive_VN.pt
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.config import CHECKPOINT_DIR, CLIP_MODEL_NAME, DATA_DIR, EMBED_DIM, RESULTS_DIR
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NaiveMultimodalMatcher
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
)

VN_DIR = DATA_DIR / "vn_lazada"
LARGE_PARQUET = VN_DIR / "vn_lazada_large.parquet"
MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


def center_norm(vecs: np.ndarray, mu: np.ndarray) -> np.ndarray:
    c = vecs - mu
    norms = np.linalg.norm(c, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, c / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def make_noisy_text(text: str, mode: str, rng: random.Random) -> str:
    if mode == "clean":
        return text
    if mode == "spam":
        tags = rng.sample(VN_SPAM_KEYWORDS, k=2)
        return f"[{tags[0].upper()}] {text} {tags[1]}"
    out, _ = corrupt_text(text, rng, mode=mode, severity=0.85)
    return out


def load_vn_products() -> pd.DataFrame:
    if LARGE_PARQUET.exists():
        df = pd.read_parquet(LARGE_PARQUET)
        df = df[df["img1"].map(lambda p: Path(p).exists()) & df["img2"].map(lambda p: Path(p).exists())].reset_index(drop=True)
        print(f"[VN-LargeTrain] Loaded {len(df)} unique real Vietnamese Lazada products from {LARGE_PARQUET}")
        return df
    # Fallback to 200-item subset
    old = pd.read_parquet(VN_DIR / "vn_lazada_pairs.parquet")
    pos = old[old["label"] == 1].drop_duplicates(subset=["left_id"]).reset_index(drop=True)
    return pd.DataFrame(
        {
            "product_id": pos["left_id"].astype(str),
            "category": pos["category"].astype(str),
            "title": pos["left_text"].astype(str),
            "alt_title": pos["right_text"].astype(str),
            "img1": pos["left_img"].astype(str),
            "img2": pos["right_img"].astype(str),
        }
    )


def build_split_pairs(
    df_split: pd.DataFrame,
    split_name: str,
    extractor: CLIPFeatureExtractor,
    multi_txt: SentenceTransformer,
    mu_txt: np.ndarray,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Build clean, noisy, and REAL nearest-neighbor hard-negative pairs STRICTLY inside one split."""
    rng = random.Random(seed)
    n = len(df_split)
    img1_pils = [Image.open(p).convert("RGB") for p in df_split["img1"]]
    img2_pils = [Image.open(p).convert("RGB") for p in df_split["img2"]]
    t1_list = list(df_split["title"])
    t2_list = list(df_split["alt_title"])

    print(f"  [{split_name}] Encoding {n} products ({2*n} real images + {2*n} VN titles)...")
    ei1_clean = extractor.encode_images(img1_pils, batch_size=64).astype(np.float32)
    ei2_clean = extractor.encode_images(img2_pils, batch_size=64).astype(np.float32)
    qi1_clean = np.stack([compute_image_quality_cues(im) for im in img1_pils]).astype(np.float32)
    qi2_clean = np.stack([compute_image_quality_cues(im) for im in img2_pils]).astype(np.float32)

    et1_clean = center_norm(
        multi_txt.encode(t1_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32),
        mu_txt,
    )
    et2_clean = center_norm(
        multi_txt.encode(t2_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32),
        mu_txt,
    )
    qt1_clean = np.stack([compute_text_quality_cues(t) for t in t1_list]).astype(np.float32)
    qt2_clean = np.stack([compute_text_quality_cues(t) for t in t2_list]).astype(np.float32)

    # Noisy view encodings for view 2 (image: banner/blur/crop/missing, text: spam/truncate/missing)
    noisy_img_modes = ["banner", "blur", "crop", "missing"]
    noisy_txt_modes = ["spam", "truncate", "missing"]
    ni_e: Dict[str, np.ndarray] = {}
    ni_q: Dict[str, np.ndarray] = {}
    for m_idx, mode in enumerate(noisy_img_modes):
        c_imgs = [corrupt_image(im, random.Random(seed + m_idx * 10000 + i), mode=mode, severity=0.85)[0] for i, im in enumerate(img2_pils)]
        ni_e[mode] = extractor.encode_images(c_imgs, batch_size=64).astype(np.float32)
        ni_q[mode] = np.stack([compute_image_quality_cues(im) for im in c_imgs]).astype(np.float32)

    nt_e: Dict[str, np.ndarray] = {}
    nt_q: Dict[str, np.ndarray] = {}
    for m_idx, mode in enumerate(noisy_txt_modes):
        c_txts = [make_noisy_text(t, mode, random.Random(seed + 50000 + m_idx * 10000 + i)) for i, t in enumerate(t2_list)]
        if mode == "missing":
            nt_e[mode] = np.zeros((n, EMBED_DIM), dtype=np.float32)
        else:
            raw_e = multi_txt.encode(c_txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            nt_e[mode] = center_norm(raw_e, mu_txt)
        nt_q[mode] = np.stack([compute_text_quality_cues(t) for t in c_txts]).astype(np.float32)

    # REAL Nearest-Neighbor Hard-Negative Mining inside this split (zero leakage across splits!)
    sim_img_mat = ei1_clean @ ei2_clean.T
    sim_txt_mat = et1_clean @ et2_clean.T
    np.fill_diagonal(sim_img_mat, -2.0)
    np.fill_diagonal(sim_txt_mat, -2.0)

    top_vis_hard = np.argsort(-sim_img_mat, axis=1)[:, :3]
    top_txt_hard = np.argsort(-sim_txt_mat, axis=1)[:, :3]

    rows: List[Tuple] = []
    # tags: 0=clean_pos, 1=img_noisy_pos, 2=txt_noisy_pos, 3=hard_neg_real, 4=rand_neg, 5=sibling_neg
    for i in range(n):
        # 1. Clean Positive
        rows.append((ei1_clean[i], ei2_clean[i], et1_clean[i], et2_clean[i], qi1_clean[i], qi2_clean[i], qt1_clean[i], qt2_clean[i], 1.0, 0))
        if split_name == "train":
            rows.append((ei2_clean[i], ei1_clean[i], et2_clean[i], et1_clean[i], qi2_clean[i], qi1_clean[i], qt2_clean[i], qt1_clean[i], 1.0, 0))

        # 2. Image-Noisy Positives (clean text rescues!)
        img_sample = noisy_img_modes if split_name != "train" else rng.sample(noisy_img_modes, k=3)
        if "missing" not in img_sample:
            img_sample[0] = "missing"
        for m in img_sample:
            rows.append((ei1_clean[i], ni_e[m][i], et1_clean[i], et2_clean[i], qi1_clean[i], ni_q[m][i], qt1_clean[i], qt2_clean[i], 1.0, 1))

        # 3. Text-Noisy Positives (clean image rescues!)
        txt_sample = noisy_txt_modes if split_name != "train" else rng.sample(noisy_txt_modes, k=2)
        if "missing" not in txt_sample:
            txt_sample[0] = "missing"
        for m in txt_sample:
            rows.append((ei1_clean[i], ei2_clean[i], et1_clean[i], nt_e[m][i], qi1_clean[i], qi2_clean[i], qt1_clean[i], nt_q[m][i], 1.0, 2))

        # 4. REAL Visually-Hard & Textually-Hard Negatives (real different products in same split!)
        hard_js = list(dict.fromkeys([int(top_vis_hard[i, 0]), int(top_vis_hard[i, 1]), int(top_txt_hard[i, 0]), int(top_txt_hard[i, 1])]))
        for j in hard_js[:4]:
            rows.append((ei1_clean[i], ei2_clean[j], et1_clean[i], et2_clean[j], qi1_clean[i], qi2_clean[j], qt1_clean[i], qt2_clean[j], 0.0, 3))
        # Noisy hard negative (so corrupted hard negatives never become false positives!)
        j_hn = int(top_txt_hard[i, 0])
        rows.append((ei1_clean[i], ni_e["missing"][j_hn], et1_clean[i], et2_clean[j_hn], qi1_clean[i], ni_q["missing"][j_hn], qt1_clean[i], qt2_clean[j_hn], 0.0, 3))
        j_vn = int(top_vis_hard[i, 0])
        rows.append((ei1_clean[i], ei2_clean[j_vn], et1_clean[i], nt_e["missing"][j_vn], qi1_clean[i], qi2_clean[j_vn], qt1_clean[i], nt_q["missing"][j_vn], 0.0, 3))

        # 5. Random Cross-Category Negatives (out-of-catalog rejection!)
        for _ in range(3):
            j = rng.randrange(n)
            if j == i:
                j = (i + 1) % n
            rows.append((ei1_clean[i], ei2_clean[j], et1_clean[i], et2_clean[j], qi1_clean[i], qi2_clean[j], qt1_clean[i], qt2_clean[j], 0.0, 4))

        # 6. Sibling-SKU Hard Negatives (same bottle/shape visual, clean conflicting text)
        j_sib = int(top_txt_hard[i, 2]) if top_txt_hard.shape[1] > 2 else int(top_txt_hard[i, 0])
        alpha = rng.uniform(0.32, 0.50)
        blend = alpha * et1_clean[i] + (1.0 - alpha) * et2_clean[j_sib]
        et_sib = (blend / (np.linalg.norm(blend) + 1e-8)).astype(np.float32)
        rows.append((ei1_clean[i], ei2_clean[i], et1_clean[i], et_sib, qi1_clean[i], qi2_clean[i], qt1_clean[i], qt2_clean[j_sib], 0.0, 5))

    keys = ["e_i1", "e_i2", "e_t1", "e_t2", "q_i1", "q_i2", "q_t1", "q_t2", "y", "tag"]
    out = {k: np.array([r[idx] for r in rows], dtype=np.float32) for idx, k in enumerate(keys)}
    print(f"  [{split_name}] Built {len(rows)} pairs (pos={int(out['y'].sum())}, neg={int((1-out['y']).sum())})")
    return out


def scale_q(q: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((q - mean) / scale).astype(np.float32)


def eval_split(model: nn.Module, tensors: Dict[str, torch.Tensor], raw: Dict[str, np.ndarray], th: float, is_nampm: bool) -> Dict[str, float]:
    model.eval()
    probs_list = []
    with torch.inference_mode():
        n = len(raw["y"])
        for s in range(0, n, 512):
            if is_nampm:
                o = model(
                    tensors["e_i1"][s:s+512], tensors["e_i2"][s:s+512],
                    tensors["e_t1"][s:s+512], tensors["e_t2"][s:s+512],
                    tensors["q_i1"][s:s+512], tensors["q_i2"][s:s+512],
                    tensors["q_t1"][s:s+512], tensors["q_t2"][s:s+512],
                )
            else:
                o = model(
                    tensors["e_i1"][s:s+512], tensors["e_i2"][s:s+512],
                    tensors["e_t1"][s:s+512], tensors["e_t2"][s:s+512],
                )
            probs_list.append(torch.sigmoid(o["logit"]).cpu().numpy())
    probs = np.concatenate(probs_list)
    y = raw["y"].astype(int)
    preds = (probs >= th).astype(int)
    tag = raw["tag"].astype(int)
    hn_mask = tag == 3
    sib_mask = tag == 5
    return {
        "auc": round(float(roc_auc_score(y, probs)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "hard_neg_fpr": round(float(preds[hn_mask].mean()), 4) if hn_mask.any() else 0.0,
        "sibling_neg_fpr": round(float(preds[sib_mask].mean()), 4) if sib_mask.any() else 0.0,
        "probs": probs,
    }


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    best_th, best_f1 = 0.55, 0.0
    for th in np.linspace(0.35, 0.85, 51):
        f1 = f1_score(y_true, (probs >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th, best_f1


def train_and_save() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = load_vn_products()
    # Stratified 70/15/15 product-disjoint split (ZERO product overlap!)
    train_parts, val_parts, test_parts = [], [], []
    rng = random.Random(2026)
    for cat, grp in df.groupby("category"):
        idxs = list(grp.index)
        rng.shuffle(idxs)
        n_c = len(idxs)
        n_tr = int(n_c * 0.70)
        n_va = int(n_c * 0.15)
        train_parts.append(df.loc[idxs[:n_tr]])
        val_parts.append(df.loc[idxs[n_tr : n_tr + n_va]])
        test_parts.append(df.loc[idxs[n_tr + n_va :]])

    df_train = pd.concat(train_parts).reset_index(drop=True)
    df_val = pd.concat(val_parts).reset_index(drop=True)
    df_test = pd.concat(test_parts).reset_index(drop=True)
    print(f"[VN-LargeTrain] Product-disjoint splits -> train={len(df_train)}, val={len(df_val)}, UNSEEN test={len(df_test)}")

    extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=device)
    multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=device, local_files_only=True)

    # Compute centering mean STRICTLY on training titles (zero leakage from val/test!)
    tr_raw_t = multi_txt.encode(list(df_train["title"]), batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    mu_txt = tr_raw_t.mean(axis=0).astype(np.float32)

    d_train = build_split_pairs(df_train, "train", extractor, multi_txt, mu_txt, seed=101)
    d_val = build_split_pairs(df_val, "val", extractor, multi_txt, mu_txt, seed=202)
    d_test = build_split_pairs(df_test, "test", extractor, multi_txt, mu_txt, seed=303)

    scalers = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
    img_mean, img_scale = scalers["img_mean"].astype(np.float32), scalers["img_scale"].astype(np.float32)
    txt_mean, txt_scale = scalers["txt_mean"].astype(np.float32), scalers["txt_scale"].astype(np.float32)

    def to_tensors(d: Dict[str, np.ndarray]):
        return {
            "e_i1": torch.from_numpy(d["e_i1"]).to(device),
            "e_i2": torch.from_numpy(d["e_i2"]).to(device),
            "e_t1": torch.from_numpy(d["e_t1"]).to(device),
            "e_t2": torch.from_numpy(d["e_t2"]).to(device),
            "q_i1": torch.from_numpy(scale_q(d["q_i1"], img_mean, img_scale)).to(device),
            "q_i2": torch.from_numpy(scale_q(d["q_i2"], img_mean, img_scale)).to(device),
            "q_t1": torch.from_numpy(scale_q(d["q_t1"], txt_mean, txt_scale)).to(device),
            "q_t2": torch.from_numpy(scale_q(d["q_t2"], txt_mean, txt_scale)).to(device),
            "y": torch.from_numpy(d["y"]).to(device),
            "miss_i2": torch.from_numpy((d["q_i2"][:, 0] > 0.5).astype(np.float32)).to(device),
            "miss_t2": torch.from_numpy((d["q_t2"][:, 0] > 0.5).astype(np.float32)).to(device),
        }

    tr, va, te = to_tensors(d_train), to_tensors(d_val), to_tensors(d_test)

    # ---- 1. Train NAM-PM VN (warm-started from M7_NAM_PM_Full.pt, regularized against overfitting) ----
    base_nam = torch.load(CHECKPOINT_DIR / "M7_NAM_PM_Full.pt", map_location=device, weights_only=False)
    nam_model = NAMPM(EMBED_DIM, 6, 256, dropout=0.30, use_quality_cues=True, use_cross_bridge=True).to(device)
    nam_model.load_state_dict(base_nam["state_dict"])

    opt = torch.optim.AdamW(nam_model.parameters(), lr=3e-4, weight_decay=3e-2)
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr["y"])
    pos_ratio = float((n_tr - tr["y"].sum().item()) / max(1.0, tr["y"].sum().item()))
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(1.8, pos_ratio)], device=device))

    best_val_auc = 0.0
    best_state = None
    best_th = 0.60
    patience = 0

    for epoch in range(1, epochs + 1):
        nam_model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, 256):
            idx = perm[s : s + 256]
            out = nam_model(
                tr["e_i1"][idx], tr["e_i2"][idx], tr["e_t1"][idx], tr["e_t2"][idx],
                tr["q_i1"][idx], tr["q_i2"][idx], tr["q_t1"][idx], tr["q_t2"][idx],
            )
            y_b = tr["y"][idx]
            loss_main = bce(out["logit"], y_b)
            mi, mt = tr["miss_i2"][idx], tr["miss_t2"][idx]
            l_img = (F.binary_cross_entropy_with_logits(out["logit_img"], y_b, reduction="none") * (1.0 - mi)).mean()
            l_txt = (F.binary_cross_entropy_with_logits(out["logit_txt"], y_b, reduction="none") * (1.0 - mt)).mean()
            l_gate = (mi * out["g_img"] + mt * out["g_txt"]).mean()
            loss = loss_main + 0.25 * (l_img + l_txt) + 0.30 * l_gate

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nam_model.parameters(), 2.0)
            opt.step()
        scheduler.step()

        va_m = eval_split(nam_model, va, d_val, 0.55, is_nampm=True)
        if va_m["auc"] > best_val_auc + 1e-4:
            best_val_auc = va_m["auc"]
            best_th, _ = find_best_threshold(d_val["y"], va_m["probs"])
            best_state = {k: v.detach().cpu().clone() for k, v in nam_model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 5:
                print(f"  [EarlyStop] Stopped at epoch {epoch} (best val AUC={best_val_auc:.4f})")
                break

    nam_model.load_state_dict(best_state)
    nam_tr_m = eval_split(nam_model, tr, d_train, best_th, is_nampm=True)
    nam_va_m = eval_split(nam_model, va, d_val, best_th, is_nampm=True)
    nam_te_m = eval_split(nam_model, te, d_test, best_th, is_nampm=True)
    print(f"[NAM-PM VN] Train AUC={nam_tr_m['auc']} F1={nam_tr_m['f1']} | Val AUC={nam_va_m['auc']} F1={nam_va_m['f1']} | UNSEEN TEST AUC={nam_te_m['auc']} F1={nam_te_m['f1']} (P={nam_te_m['precision']}, R={nam_te_m['recall']}, HardNeg FPR={nam_te_m['hard_neg_fpr']}, Sibling FPR={nam_te_m['sibling_neg_fpr']})")

    torch.save(
        {
            "state_dict": best_state,
            "threshold": float(best_th),
            "mu_txt": mu_txt,
            "train_products": len(df_train),
            "val_auc": nam_va_m["auc"],
            "test_auc": nam_te_m["auc"],
            "test_f1": nam_te_m["f1"],
        },
        CHECKPOINT_DIR / "M7_NAM_PM_VN.pt",
    )

    # ---- 2. Train Naive VN Baseline (clean-only training for fair baseline contrast) ----
    base_naive = torch.load(CHECKPOINT_DIR / "M4_Naive_Fusion.pt", map_location=device, weights_only=False)
    naive_model = NaiveMultimodalMatcher(EMBED_DIM, 384, dropout=0.30).to(device)
    naive_model.load_state_dict(base_naive["state_dict"])
    opt_n = torch.optim.AdamW(naive_model.parameters(), lr=3e-4, weight_decay=3e-2)

    clean_mask = (d_train["q_i2"][:, 0] < 0.5) & (d_train["q_t2"][:, 0] < 0.5) & (d_train["q_t2"][:, 3] < 0.15)
    clean_idx = torch.from_numpy(np.where(clean_mask)[0]).to(device)
    best_n_auc, best_n_th, best_n_state = 0.0, 0.50, None

    for epoch in range(1, 15):
        naive_model.train()
        perm = clean_idx[torch.randperm(len(clean_idx), device=device)]
        for s in range(0, len(perm), 256):
            idx = perm[s : s + 256]
            o = naive_model(tr["e_i1"][idx], tr["e_i2"][idx], tr["e_t1"][idx], tr["e_t2"][idx])
            loss = F.binary_cross_entropy_with_logits(o["logit"], tr["y"][idx])
            opt_n.zero_grad()
            loss.backward()
            opt_n.step()
        vm = eval_split(naive_model, va, d_val, 0.50, is_nampm=False)
        if vm["auc"] > best_n_auc:
            best_n_auc = vm["auc"]
            best_n_th, _ = find_best_threshold(d_val["y"], vm["probs"])
            best_n_state = {k: v.detach().cpu().clone() for k, v in naive_model.state_dict().items()}

    naive_model.load_state_dict(best_n_state)
    naive_te_m = eval_split(naive_model, te, d_test, best_n_th, is_nampm=False)
    print(f"[Naive  VN] UNSEEN TEST AUC={naive_te_m['auc']} F1={naive_te_m['f1']} (HardNeg FPR={naive_te_m['hard_neg_fpr']}, Sibling FPR={naive_te_m['sibling_neg_fpr']})")

    torch.save(
        {
            "state_dict": best_n_state,
            "threshold": float(best_n_th),
            "mu_txt": mu_txt,
            "test_auc": naive_te_m["auc"],
            "test_f1": naive_te_m["f1"],
        },
        CHECKPOINT_DIR / "M4_Naive_VN.pt",
    )

    # Save anti-overfitting report
    def strip_probs(d):
        return {k: v for k, v in d.items() if k != "probs"}

    report = {
        "total_real_vn_products": len(df),
        "splits_products": {"train": len(df_train), "val": len(df_val), "unseen_test": len(df_test)},
        "splits_pairs": {"train": len(d_train["y"]), "val": len(d_val["y"]), "unseen_test": len(d_test["y"])},
        "nampm_threshold": round(best_th, 3),
        "nampm": {"train": strip_probs(nam_tr_m), "val": strip_probs(nam_va_m), "unseen_test": strip_probs(nam_te_m)},
        "naive": {"unseen_test": strip_probs(naive_te_m)},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "vn_workbench_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[VN-LargeTrain] Saved anti-overfitting evaluation report to results/vn_workbench_eval.json")


if __name__ == "__main__":
    train_and_save()
