"""Part 4: Generalized Anti-Overfitting Training & Leave-One-Category-Out (LOCO) Benchmark for NAM-PM v2.

Directly solves memorization ("học vẹt") and T0 covariate shift by:
  1. Fitting VN-native quality cue scalers (`checkpoints/cue_scalers_vn.npz`) strictly on train split
     (no longer borrowing English Amazon `cue_scalers.npz`!).
  2. Using uncentered aligned CLIP + mCLIP vectors (no static T0 `mu_txt` distortion across domains!)
     paired with real Cross-Encoder + Structural Lexical features (`src.cross_reranker`).
  3. Using realistic fixed augmentations (`crop`, `truncate`, `diacritic_drop`, `reorder`,
     `seller_rewrite`, `banner`, `blur`, `missing`) and REAL hard negatives (plus realistic
     token-mutated sibling negatives — NO fake vector interpolation!).
  4. Training compact domain-invariant `NAMPMv2` (~110K params) with Label Smoothing + Cosine LR +
     Temperature Scaling calibration on validation split.
  5. Evaluating HONESTLY on:
     - Standard Unseen-Product Test Split (224 unseen VN products)
     - Leave-One-Category-Out (LOCO) Unseen-Category Benchmark (entire category held out from training!)
     - 64-pair 8-Domain Out-of-T0 Stress Benchmark (`src.ood_benchmark`)
  6. Saving `checkpoints/M8_NAM_PM_v2.pt` + compact `T0` Experience Replay buffer
     (`checkpoints/t0_replay_buffer.npz`) for Part 5 Continual Learning!
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.attribute_verifier import apply_sku_calibration, verify_sku_consistency
from src.config import CHECKPOINT_DIR, CLIP_MODEL_NAME, DATA_DIR, EMBED_DIM, RESULTS_DIR
from src.cross_reranker import MultilingualCrossReranker, compute_lexical_alignment_features
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NAMPMv2, fit_temperature_scaling
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    apply_domain_cue_scaler,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    fit_domain_cue_scalers,
)
from src.ood_benchmark import compute_ece, evaluate_matcher_on_ood, get_ood_unseen_domain_pairs

VN_DIR = DATA_DIR / "vn_lazada"
LARGE_PARQUET = VN_DIR / "vn_lazada_large.parquet"
MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
V2_CHECKPOINT = CHECKPOINT_DIR / "M8_NAM_PM_v2.pt"
VN_SCALER_PATH = CHECKPOINT_DIR / "cue_scalers_vn.npz"
REPLAY_BUFFER_PATH = CHECKPOINT_DIR / "t0_replay_buffer.npz"


def mutate_realistic_sibling_title(title: str, rng: random.Random) -> Optional[str]:
    """Create a realistic token-level sibling-SKU negative (swap model number, volume/weight, or color)
    instead of fake embedding vector interpolation!"""
    s = (title or "").strip()
    if len(s) < 8:
        return None

    # 1. Mutate numeric spec (e.g. 473ml -> 236ml, 500g -> 1000g, 128GB -> 256GB, 2000W -> 1500W)
    spec_m = re.search(r"\b(\d+(?:\.\d+)?)\s*(ml|l|lít|g|gr|kg|gb|tb|w|mm|cm)\b", s, flags=re.IGNORECASE)
    if spec_m:
        val = float(spec_m.group(1))
        unit = spec_m.group(2)
        new_val = round(val * rng.choice([0.5, 2.0]), 1)
        if new_val == int(new_val):
            new_str = f"{int(new_val)}{unit}"
        else:
            new_str = f"{new_val}{unit}"
        if new_str.lower() != spec_m.group(0).lower():
            return s[: spec_m.start()] + new_str + s[spec_m.end() :]

    # 2. Mutate alphanumeric model code (e.g. SHD6011 -> SHD6089)
    code_m = re.search(r"\b([A-Za-z]{2,4}[-]?)(\d{2,5})\b", s)
    if code_m:
        pref, digits = code_m.group(1), code_m.group(2)
        num = int(digits)
        delta = rng.choice([1, 2, 4, 10, 20])
        new_num = num + delta
        return s[: code_m.start()] + f"{pref}{new_num}" + s[code_m.end() :]

    # 3. Swap Vietnamese color word
    color_swaps = [
        ("màu đen", "màu trắng"), ("màu trắng", "màu đen"),
        ("xanh dương", "xanh lá"), ("xanh lá", "xanh dương"),
        ("màu đỏ", "màu xanh dương"), ("màu hồng", "màu vàng"),
    ]
    low = s.lower()
    for c_from, c_to in color_swaps:
        if c_from in low:
            idx = low.index(c_from)
            return s[:idx] + c_to + s[idx + len(c_from) :]

    # 4. Append conflicting edition tier (Pro / Ultra / Compact)
    tier_add = rng.choice(["Pro", "Ultra", "Plus", "Mini"])
    if tier_add.lower() not in low:
        return f"{s} {tier_add}"
    return None


def _pack_cross_feat_row(ce_dict: Dict[str, float]) -> np.ndarray:
    return np.array(
        [
            ce_dict["ce_prob"],
            ce_dict["tok_jaccard"],
            ce_dict["tok_containment"],
            ce_dict["char_ngram_dice"],
            ce_dict["alnum_overlap"],
            ce_dict["alnum_conflict_ratio"],
        ],
        dtype=np.float32,
    )


def load_vn_products_df() -> pd.DataFrame:
    df = pd.read_parquet(LARGE_PARQUET)

    def _res(p: Any) -> str:
        pp = Path(str(p))
        if pp.exists():
            return str(pp)
        alt = VN_DIR / "images" / pp.name
        return str(alt)

    df = df.copy()
    df["img1"] = df["img1"].map(_res)
    df["img2"] = df["img2"].map(_res)
    df = df[df["img1"].map(lambda p: Path(p).exists()) & df["img2"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    return df


def encode_split_for_v2(
    df_split: pd.DataFrame,
    split_name: str,
    extractor: CLIPFeatureExtractor,
    multi_txt: SentenceTransformer,
    reranker: MultilingualCrossReranker,
    seed: int,
) -> Dict[str, Any]:
    """Build realistic cross-seller noisy & hard-negative pairs STRICTLY within one product-disjoint split."""
    rng = random.Random(seed)
    n = len(df_split)
    img1_pils = [Image.open(p).convert("RGB") for p in df_split["img1"]]
    img2_pils = [Image.open(p).convert("RGB") for p in df_split["img2"]]
    t1_list = list(df_split["title"].astype(str))

    # Realistic cross-seller second title (breaks the trivial 20%-word-drop shortcut!)
    t2_clean_list = [
        corrupt_text(t, random.Random(seed + 777 + i), mode="seller_rewrite", severity=0.65)[0]
        for i, t in enumerate(t1_list)
    ]

    print(f"  [v2:{split_name}] Encoding {n} products ({2*n} images + {2*n} realistic VN titles)...")
    ei1 = extractor.encode_images(img1_pils, batch_size=64).astype(np.float32)
    ei2 = extractor.encode_images(img2_pils, batch_size=64).astype(np.float32)
    qi1 = np.stack([compute_image_quality_cues(im) for im in img1_pils]).astype(np.float32)
    qi2 = np.stack([compute_image_quality_cues(im) for im in img2_pils]).astype(np.float32)

    # IMPORTANT: Keep mCLIP embeddings L2-normalized WITHOUT static T0 mean-centering so OOD domains stay aligned!
    et1 = multi_txt.encode(t1_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    et2 = multi_txt.encode(t2_clean_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    qt1 = np.stack([compute_text_quality_cues(t) for t in t1_list]).astype(np.float32)
    qt2 = np.stack([compute_text_quality_cues(t) for t in t2_clean_list]).astype(np.float32)

    # Now ALL image & text noise modes are genuinely active (crop & truncate fixed!)
    noisy_img_modes = ["banner", "blur", "crop", "missing"]
    noisy_txt_modes = ["spam", "truncate", "diacritic_drop", "missing"]

    ni_e: Dict[str, np.ndarray] = {}
    ni_q: Dict[str, np.ndarray] = {}
    for m_idx, mode in enumerate(noisy_img_modes):
        c_imgs = [corrupt_image(im, random.Random(seed + m_idx * 10000 + i), mode=mode, severity=0.82)[0] for i, im in enumerate(img2_pils)]
        if mode == "missing":
            ni_e[mode] = np.zeros((n, EMBED_DIM), dtype=np.float32)
        else:
            ni_e[mode] = extractor.encode_images(c_imgs, batch_size=64).astype(np.float32)
        ni_q[mode] = np.stack([compute_image_quality_cues(im) for im in c_imgs]).astype(np.float32)

    nt_e: Dict[str, np.ndarray] = {}
    nt_q: Dict[str, np.ndarray] = {}
    nt_txt: Dict[str, List[str]] = {}
    for m_idx, mode in enumerate(noisy_txt_modes):
        c_txts = []
        for i, t in enumerate(t1_list):
            if mode == "spam":
                tags = random.Random(seed + 50000 + i).sample(VN_SPAM_KEYWORDS, k=2)
                c_txts.append(f"[{tags[0].upper()}] {t2_clean_list[i]} {tags[1]}")
            else:
                c_txts.append(corrupt_text(t, random.Random(seed + 50000 + m_idx * 10000 + i), mode=mode, severity=0.80)[0])
        nt_txt[mode] = c_txts
        if mode == "missing":
            nt_e[mode] = np.zeros((n, EMBED_DIM), dtype=np.float32)
        else:
            nt_e[mode] = multi_txt.encode(c_txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        nt_q[mode] = np.stack([compute_text_quality_cues(t) for t in c_txts]).astype(np.float32)

    # Real token-mutated sibling negatives (encoded genuinely through mCLIP + Cross-Encoder!)
    sib_titles: List[Optional[str]] = [mutate_realistic_sibling_title(t, random.Random(seed + 90000 + i)) for i, t in enumerate(t1_list)]
    valid_sib_idx = [i for i, st in enumerate(sib_titles) if st is not None]
    sib_embs = np.zeros((n, EMBED_DIM), dtype=np.float32)
    sib_qs = np.zeros((n, 6), dtype=np.float32)
    if valid_sib_idx:
        s_texts = [sib_titles[i] for i in valid_sib_idx]
        s_enc = multi_txt.encode(s_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        for pos, orig_i in enumerate(valid_sib_idx):
            sib_embs[orig_i] = s_enc[pos]
            sib_qs[orig_i] = compute_text_quality_cues(s_texts[pos])

    # Nearest-neighbor hard negative mining strictly within split
    sim_i = ei1 @ ei2.T
    sim_t = et1 @ et2.T
    np.fill_diagonal(sim_i, -2.0)
    np.fill_diagonal(sim_t, -2.0)
    top_vis = np.argsort(-sim_i, axis=1)[:, :2]
    top_txt = np.argsort(-sim_t, axis=1)[:, :2]

    # Collect pair indices and raw texts for batched Cross-Encoder scoring
    pair_specs: List[Tuple] = []
    pair_texts: List[Tuple[str, str]] = []

    # tags: 0=clean/paraphrase_pos, 1=img_noisy_pos, 2=txt_noisy_pos, 3=hard_neg_real, 4=rand_neg, 5=sibling_neg
    for i in range(n):
        # 1. Cross-seller paraphrase positive
        pair_specs.append((ei1[i], ei2[i], et1[i], et2[i], qi1[i], qi2[i], qt1[i], qt2[i], 1.0, 0))
        pair_texts.append((t1_list[i], t2_clean_list[i]))

        # 2. Image-noisy positives (pick 2 modes including missing or banner/crop)
        im_modes = ["missing", rng.choice(["banner", "blur", "crop"])]
        for m in im_modes:
            pair_specs.append((ei1[i], ni_e[m][i], et1[i], et2[i], qi1[i], ni_q[m][i], qt1[i], qt2[i], 1.0, 1))
            pair_texts.append((t1_list[i], t2_clean_list[i]))

        # 3. Text-noisy positives (pick 2 modes: missing + spam/truncate/diacritic)
        tx_modes = ["missing", rng.choice(["spam", "truncate", "diacritic_drop"])]
        for m in tx_modes:
            pair_specs.append((ei1[i], ei2[i], et1[i], nt_e[m][i], qi1[i], qi2[i], qt1[i], nt_q[m][i], 1.0, 2))
            pair_texts.append((t1_list[i], nt_txt[m][i]))

        # 4. Real visually-hard & textually-hard negatives
        hard_js = list(dict.fromkeys([int(top_vis[i, 0]), int(top_txt[i, 0]), int(top_vis[i, 1]), int(top_txt[i, 1])]))
        for j in hard_js[:3]:
            pair_specs.append((ei1[i], ei2[j], et1[i], et2[j], qi1[i], qi2[j], qt1[i], qt2[j], 0.0, 3))
            pair_texts.append((t1_list[i], t2_clean_list[j]))

        # Noisy hard negative (missing image + hard text neg; missing text + hard visual neg)
        j_t0 = int(top_txt[i, 0])
        pair_specs.append((ei1[i], ni_e["missing"][j_t0], et1[i], et2[j_t0], qi1[i], ni_q["missing"][j_t0], qt1[i], qt2[j_t0], 0.0, 3))
        pair_texts.append((t1_list[i], t2_clean_list[j_t0]))

        # 5. Random cross-category negatives
        for _ in range(2):
            j = rng.randrange(n)
            if j == i:
                j = (i + 1) % n
            pair_specs.append((ei1[i], ei2[j], et1[i], et2[j], qi1[i], qi2[j], qt1[i], qt2[j], 0.0, 4))
            pair_texts.append((t1_list[i], t2_clean_list[j]))

        # 6. Realistic Token-Mutated Sibling Negative (same packaging photos, conflicting spec/model/tier!)
        if sib_titles[i] is not None:
            pair_specs.append((ei1[i], ei2[i], et1[i], sib_embs[i], qi1[i], qi2[i], qt1[i], sib_qs[i], 0.0, 5))
            pair_texts.append((t1_list[i], sib_titles[i]))

    print(f"  [v2:{split_name}] Scoring {len(pair_texts)} pairs with Multilingual Cross-Encoder (symmetric=False for fast train, True on eval)...")
    ce_list = reranker.score_pairs(pair_texts, batch_size=64, symmetric=(split_name != "train"))
    cross_feats = np.stack([_pack_cross_feat_row(c) for c in ce_list], axis=0).astype(np.float32)

    keys = ["e_i1", "e_i2", "e_t1", "e_t2", "q_i1", "q_i2", "q_t1", "q_t2", "y", "tag"]
    out: Dict[str, Any] = {k: np.array([r[idx] for r in pair_specs], dtype=np.float32) for idx, k in enumerate(keys)}
    out["cross_feats"] = cross_feats
    out["titles"] = pair_texts
    # Store compact product prototypes for OOD distance estimation (mean of normalized e_img & e_txt)
    out["proto_img"] = ei1
    out["proto_txt"] = et1
    print(f"  [v2:{split_name}] Built {len(pair_specs)} pairs (pos={int(out['y'].sum())}, neg={int((1-out['y']).sum())})")
    return out


def eval_v2_split(
    model: NAMPMv2,
    tensors: Dict[str, torch.Tensor],
    raw: Dict[str, Any],
    th: float,
    apply_verifier: bool = False,
) -> Dict[str, Any]:
    model.eval()
    probs_list, raw_logits_list, unc_list = [], [], []
    with torch.inference_mode():
        n = len(raw["y"])
        for s in range(0, n, 512):
            o = model(
                tensors["e_i1"][s : s + 512], tensors["e_i2"][s : s + 512],
                tensors["e_t1"][s : s + 512], tensors["e_t2"][s : s + 512],
                tensors["q_i1"][s : s + 512], tensors["q_i2"][s : s + 512],
                tensors["q_t1"][s : s + 512], tensors["q_t2"][s : s + 512],
                tensors["cross_feats"][s : s + 512],
            )
            probs_list.append(o["prob"].cpu().numpy())
            raw_logits_list.append(o["raw_logit"].cpu().numpy())
            unc_list.append(o["uncertainty"].cpu().numpy())

    probs = np.concatenate(probs_list)
    raw_logits = np.concatenate(raw_logits_list)
    unc = np.concatenate(unc_list)

    if apply_verifier and "titles" in raw:
        cal = probs.copy()
        for i, (ta, tb) in enumerate(raw["titles"]):
            if ta.strip() and tb.strip() and cal[i] >= 0.30:
                aud = verify_sku_consistency(ta, tb)
                cal[i] = apply_sku_calibration(float(cal[i]), aud)
        probs = cal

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
        "ece": compute_ece(y, probs),
        "mean_uncertainty": round(float(unc.mean()), 4),
        "probs": probs,
        "raw_logits": raw_logits,
    }


def _find_best_th(y: np.ndarray, probs: np.ndarray) -> float:
    best_th, best_f1 = 0.50, -1.0
    for th in np.linspace(0.35, 0.75, 41):
        f1 = float(f1_score(y, (probs >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return round(best_th, 3)


def fit_nampm_v2_model(
    d_train: Dict[str, Any],
    d_val: Dict[str, Any],
    scalers: Dict[str, np.ndarray],
    device: str,
    epochs: int = 20,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-2,
    label_smooth: float = 0.04,
) -> Tuple[NAMPMv2, float, float]:
    """Train NAMPMv2 + Temperature Scaling cleanly from scratch on (d_train, d_val)."""
    torch.manual_seed(42)
    np.random.seed(42)

    def _to_t(d: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {
            "e_i1": torch.from_numpy(d["e_i1"]).to(device),
            "e_i2": torch.from_numpy(d["e_i2"]).to(device),
            "e_t1": torch.from_numpy(d["e_t1"]).to(device),
            "e_t2": torch.from_numpy(d["e_t2"]).to(device),
            "q_i1": torch.from_numpy(apply_domain_cue_scaler(d["q_i1"], scalers["img_mean"], scalers["img_scale"])).to(device),
            "q_i2": torch.from_numpy(apply_domain_cue_scaler(d["q_i2"], scalers["img_mean"], scalers["img_scale"])).to(device),
            "q_t1": torch.from_numpy(apply_domain_cue_scaler(d["q_t1"], scalers["txt_mean"], scalers["txt_scale"])).to(device),
            "q_t2": torch.from_numpy(apply_domain_cue_scaler(d["q_t2"], scalers["txt_mean"], scalers["txt_scale"])).to(device),
            "cross_feats": torch.from_numpy(d["cross_feats"]).to(device),
            "y": torch.from_numpy(d["y"]).to(device),
            "miss_i2": torch.from_numpy((d["q_i2"][:, 0] > 0.5).astype(np.float32)).to(device),
            "miss_t2": torch.from_numpy((d["q_t2"][:, 0] > 0.5).astype(np.float32)).to(device),
            "is_sib": torch.from_numpy((d["tag"] == 5).astype(np.float32)).to(device),
        }

    tr, va = _to_t(d_train), _to_t(d_val)
    model = NAMPMv2(EMBED_DIM, quality_dim=6, bottleneck=64, hidden_dim=64, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr["y"])
    pos_ratio = float((n_tr - tr["y"].sum().item()) / max(1.0, tr["y"].sum().item()))
    pos_w = torch.tensor([min(1.6, max(0.8, pos_ratio))], device=device)

    best_auc = 0.0
    best_state = None
    patience = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, 256):
            idx = perm[s : s + 256]
            out = model(
                tr["e_i1"][idx], tr["e_i2"][idx], tr["e_t1"][idx], tr["e_t2"][idx],
                tr["q_i1"][idx], tr["q_i2"][idx], tr["q_t1"][idx], tr["q_t2"][idx],
                tr["cross_feats"][idx],
            )
            y_b = tr["y"][idx]
            y_smooth = y_b * (1.0 - label_smooth) + 0.5 * label_smooth
            # Upweight hard sibling negatives slightly so the model learns strong sibling discrimination
            sample_w = 1.0 + 0.65 * tr["is_sib"][idx]
            loss_main = (F.binary_cross_entropy_with_logits(out["raw_logit"], y_smooth, pos_weight=pos_w, reduction="none") * sample_w).mean()

            mi, mt = tr["miss_i2"][idx], tr["miss_t2"][idx]
            # Mask visual branch on sibling negatives (whose images ARE the same bottle!) and missing images
            vis_mask = (1.0 - mi) * (1.0 - tr["is_sib"][idx])
            txt_mask = 1.0 - mt
            l_img = (F.binary_cross_entropy_with_logits(out["logit_img"], y_smooth, reduction="none") * vis_mask).sum() / (vis_mask.sum() + 1e-6)
            l_txt = (F.binary_cross_entropy_with_logits(out["logit_txt"], y_smooth, reduction="none") * txt_mask).sum() / (txt_mask.sum() + 1e-6)
            # Gate supervision: down-weight missing OR banner/spam corrupted modalities!
            bad_i = torch.clamp(mi + (tr["q_i2"][idx, 3] > 1.2).float(), 0.0, 1.0)
            bad_t = torch.clamp(mt + (tr["q_t2"][idx, 3] > 1.2).float(), 0.0, 1.0)
            l_gate = (bad_i * out["g_img"] + bad_t * out["g_txt"]).mean()
            loss = loss_main + 0.25 * (l_img + l_txt) + 0.35 * l_gate

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        vm = eval_v2_split(model, va, d_val, th=0.50, apply_verifier=False)
        if vm["auc"] > best_auc + 1e-4:
            best_auc = vm["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 6:
                break

    model.load_state_dict(best_state)
    # Fit Temperature Scaling strictly on Validation Split to minimize ECE!
    vm_pre = eval_v2_split(model, va, d_val, th=0.50, apply_verifier=False)
    temp = fit_temperature_scaling(
        model,
        torch.from_numpy(vm_pre["raw_logits"]).to(device),
        va["y"],
    )
    vm_post = eval_v2_split(model, va, d_val, th=0.50, apply_verifier=False)
    best_th = _find_best_th(d_val["y"], vm_post["probs"])
    return model, best_th, temp


def _score_ood_with_v1(
    extractor: CLIPFeatureExtractor,
    multi_txt: SentenceTransformer,
    device: str,
) -> Dict[str, Any]:
    """Evaluate OLD M7_NAM_PM_VN.pt (v1) on the 64-pair 8-domain OOD benchmark (text-only / gray placeholder image)."""
    v1_ckpt = torch.load(CHECKPOINT_DIR / "M7_NAM_PM_VN.pt", map_location=device, weights_only=False)
    mu_txt = np.asarray(v1_ckpt["mu_txt"], dtype=np.float32)
    scalers_old = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
    v1_model = NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True).to(device)
    v1_model.load_state_dict(v1_ckpt["state_dict"])
    v1_model.eval()
    v1_th = max(0.50, float(v1_ckpt["threshold"]))

    pairs = get_ood_unseen_domain_pairs()
    # Use neutral placeholder image for both sides so we measure pure semantic/title OOD generalization cleanly
    blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
    e_blank = extractor.encode_images([blank])[0].astype(np.float32)
    q_blank = ((compute_image_quality_cues(blank) - scalers_old["img_mean"]) / scalers_old["img_scale"]).astype(np.float32)

    ta_list = [p.title_a for p in pairs]
    tb_list = [p.title_b for p in pairs]
    ra = multi_txt.encode(ta_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    rb = multi_txt.encode(tb_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    ca = ra - mu_txt
    ca = ca / np.maximum(np.linalg.norm(ca, axis=-1, keepdims=True), 1e-8)
    cb = rb - mu_txt
    cb = cb / np.maximum(np.linalg.norm(cb, axis=-1, keepdims=True), 1e-8)
    qa = np.stack([((compute_text_quality_cues(t) - scalers_old["txt_mean"]) / scalers_old["txt_scale"]) for t in ta_list]).astype(np.float32)
    qb = np.stack([((compute_text_quality_cues(t) - scalers_old["txt_mean"]) / scalers_old["txt_scale"]) for t in tb_list]).astype(np.float32)

    B = len(pairs)
    with torch.inference_mode():
        o = v1_model(
            torch.from_numpy(np.repeat(e_blank[None, :], B, axis=0)).to(device),
            torch.from_numpy(np.repeat(e_blank[None, :], B, axis=0)).to(device),
            torch.from_numpy(ca).to(device),
            torch.from_numpy(cb).to(device),
            torch.from_numpy(np.repeat(q_blank[None, :], B, axis=0)).to(device),
            torch.from_numpy(np.repeat(q_blank[None, :], B, axis=0)).to(device),
            torch.from_numpy(qa).to(device),
            torch.from_numpy(qb).to(device),
        )
        probs = torch.sigmoid(o["logit"]).cpu().numpy()

    score_map = {p.pair_id: float(probs[i]) for i, p in enumerate(pairs)}
    return evaluate_matcher_on_ood(pairs, lambda p: score_map[p.pair_id], threshold=v1_th)


def score_ood_with_v2(
    model: NAMPMv2,
    scalers: Dict[str, np.ndarray],
    th: float,
    multi_txt: SentenceTransformer,
    reranker: MultilingualCrossReranker,
    device: str,
    use_verifier: bool = True,
) -> Dict[str, Any]:
    """Evaluate NEW NAMPMv2 (+ Cross-Encoder + optional Domain-Agnostic Verifier) on the 64-pair OOD suite."""
    pairs = get_ood_unseen_domain_pairs()
    B = len(pairs)
    ta_list = [p.title_a for p in pairs]
    tb_list = [p.title_b for p in pairs]

    e_zero = np.zeros((B, EMBED_DIM), dtype=np.float32)
    blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
    q_blank = apply_domain_cue_scaler(compute_image_quality_cues(blank), scalers["img_mean"], scalers["img_scale"])
    q_i = np.repeat(q_blank[None, :], B, axis=0)

    et_a = multi_txt.encode(ta_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    et_b = multi_txt.encode(tb_list, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    qt_a = apply_domain_cue_scaler(np.stack([compute_text_quality_cues(t) for t in ta_list]), scalers["txt_mean"], scalers["txt_scale"])
    qt_b = apply_domain_cue_scaler(np.stack([compute_text_quality_cues(t) for t in tb_list]), scalers["txt_mean"], scalers["txt_scale"])

    ce_list = reranker.score_pairs(list(zip(ta_list, tb_list)), batch_size=32, symmetric=True)
    cf = np.stack([_pack_cross_feat_row(c) for c in ce_list], axis=0).astype(np.float32)

    model.eval()
    with torch.inference_mode():
        o = model(
            torch.from_numpy(e_zero).to(device),
            torch.from_numpy(e_zero).to(device),
            torch.from_numpy(et_a).to(device),
            torch.from_numpy(et_b).to(device),
            torch.from_numpy(q_i).to(device),
            torch.from_numpy(q_i).to(device),
            torch.from_numpy(qt_a).to(device),
            torch.from_numpy(qt_b).to(device),
            torch.from_numpy(cf).to(device),
        )
        probs = o["prob"].cpu().numpy()

    final_probs: Dict[str, float] = {}
    for i, p in enumerate(pairs):
        pr = float(probs[i])
        if use_verifier:
            aud = verify_sku_consistency(p.title_a, p.title_b)
            pr = apply_sku_calibration(pr, aud)
        final_probs[p.pair_id] = pr

    return evaluate_matcher_on_ood(pairs, lambda p: final_probs[p.pair_id], threshold=th)


def run_train_and_loco_benchmark(loco_heldout_category: str = "electronic") -> Dict[str, Any]:
    """Train production NAM-PM v2 + run honest LOCO Unseen-Category & 8-Domain OOD Before/After Benchmarks."""
    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_vn_products_df()
    print(f"[Part4] Loaded {len(df)} VN Lazada products on {device}")

    extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=device)
    multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=device)
    reranker = MultilingualCrossReranker(device=device)

    # ------------------------------------------------------------------
    # A. Standard Stratified Product-Disjoint Split (70/15/15) -> Production NAM-PM v2
    # ------------------------------------------------------------------
    train_parts, val_parts, test_parts = [], [], []
    rng = random.Random(2026)
    for _, grp in df.groupby("category"):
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

    d_train = encode_split_for_v2(df_train, "train", extractor, multi_txt, reranker, seed=101)
    d_val = encode_split_for_v2(df_val, "val", extractor, multi_txt, reranker, seed=202)
    d_test = encode_split_for_v2(df_test, "test", extractor, multi_txt, reranker, seed=303)

    # Fit VN-native quality cue scalers strictly on training split!
    vn_scalers = fit_domain_cue_scalers(
        np.concatenate([d_train["q_i1"], d_train["q_i2"]], axis=0),
        np.concatenate([d_train["q_t1"], d_train["q_t2"]], axis=0),
    )
    np.savez(VN_SCALER_PATH, **vn_scalers)

    def _to_eval_t(d: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {
            "e_i1": torch.from_numpy(d["e_i1"]).to(device),
            "e_i2": torch.from_numpy(d["e_i2"]).to(device),
            "e_t1": torch.from_numpy(d["e_t1"]).to(device),
            "e_t2": torch.from_numpy(d["e_t2"]).to(device),
            "q_i1": torch.from_numpy(apply_domain_cue_scaler(d["q_i1"], vn_scalers["img_mean"], vn_scalers["img_scale"])).to(device),
            "q_i2": torch.from_numpy(apply_domain_cue_scaler(d["q_i2"], vn_scalers["img_mean"], vn_scalers["img_scale"])).to(device),
            "q_t1": torch.from_numpy(apply_domain_cue_scaler(d["q_t1"], vn_scalers["txt_mean"], vn_scalers["txt_scale"])).to(device),
            "q_t2": torch.from_numpy(apply_domain_cue_scaler(d["q_t2"], vn_scalers["txt_mean"], vn_scalers["txt_scale"])).to(device),
            "cross_feats": torch.from_numpy(d["cross_feats"]).to(device),
            "y": torch.from_numpy(d["y"]).to(device),
        }

    model_v2, th_v2, temp_v2 = fit_nampm_v2_model(d_train, d_val, vn_scalers, device=device, epochs=22)
    tr_m = eval_v2_split(model_v2, _to_eval_t(d_train), d_train, th_v2, apply_verifier=False)
    va_m = eval_v2_split(model_v2, _to_eval_t(d_val), d_val, th_v2, apply_verifier=False)
    te_m_neural = eval_v2_split(model_v2, _to_eval_t(d_test), d_test, th_v2, apply_verifier=False)
    te_m_full = eval_v2_split(model_v2, _to_eval_t(d_test), d_test, th_v2, apply_verifier=True)

    # Save production NAM-PM v2 checkpoint + OOD prototype bank (mean-pooled product vectors)
    proto_img = d_train["proto_img"].astype(np.float16)
    proto_txt = d_train["proto_txt"].astype(np.float16)
    torch.save(
        {
            "arch": "NAMPMv2",
            "state_dict": {k: v.detach().cpu() for k, v in model_v2.state_dict().items()},
            "threshold": float(th_v2),
            "temperature": float(temp_v2),
            "scalers": vn_scalers,
            "proto_img": proto_img,
            "proto_txt": proto_txt,
            "train_products": len(df_train),
            "val_auc": va_m["auc"],
            "test_auc": te_m_neural["auc"],
            "test_f1": te_m_neural["f1"],
            "test_full_f1": te_m_full["f1"],
            "test_ece": te_m_neural["ece"],
        },
        V2_CHECKPOINT,
    )

    # Save compact T0 Experience Replay buffer (1,600 stratified train pairs + 600 holdout test pairs) for Part 5 Continual Learning!
    rng_np = np.random.default_rng(42)
    rep_idx = rng_np.choice(len(d_train["y"]), size=min(1600, len(d_train["y"])), replace=False)
    hold_idx = rng_np.choice(len(d_test["y"]), size=min(600, len(d_test["y"])), replace=False)
    np.savez_compressed(
        REPLAY_BUFFER_PATH,
        rep_e_i1=d_train["e_i1"][rep_idx].astype(np.float16),
        rep_e_i2=d_train["e_i2"][rep_idx].astype(np.float16),
        rep_e_t1=d_train["e_t1"][rep_idx].astype(np.float16),
        rep_e_t2=d_train["e_t2"][rep_idx].astype(np.float16),
        rep_q_i1=d_train["q_i1"][rep_idx].astype(np.float32),
        rep_q_i2=d_train["q_i2"][rep_idx].astype(np.float32),
        rep_q_t1=d_train["q_t1"][rep_idx].astype(np.float32),
        rep_q_t2=d_train["q_t2"][rep_idx].astype(np.float32),
        rep_cf=d_train["cross_feats"][rep_idx].astype(np.float32),
        rep_y=d_train["y"][rep_idx].astype(np.float32),
        hold_e_i1=d_test["e_i1"][hold_idx].astype(np.float16),
        hold_e_i2=d_test["e_i2"][hold_idx].astype(np.float16),
        hold_e_t1=d_test["e_t1"][hold_idx].astype(np.float16),
        hold_e_t2=d_test["e_t2"][hold_idx].astype(np.float16),
        hold_q_i1=d_test["q_i1"][hold_idx].astype(np.float32),
        hold_q_i2=d_test["q_i2"][hold_idx].astype(np.float32),
        hold_q_t1=d_test["q_t1"][hold_idx].astype(np.float32),
        hold_q_t2=d_test["q_t2"][hold_idx].astype(np.float32),
        hold_cf=d_test["cross_feats"][hold_idx].astype(np.float32),
        hold_y=d_test["y"][hold_idx].astype(np.float32),
    )

    # ------------------------------------------------------------------
    # B. Leave-One-Category-Out (LOCO) Zero-Shot Unseen Category Benchmark!
    #    Train strictly on 4 categories; test on the 1 completely UNSEEN category!
    # ------------------------------------------------------------------
    print(f"\n[Part4:LOCO] Holding out entire category '{loco_heldout_category}' from training...")
    df_loco_seen = df[df["category"] != loco_heldout_category].reset_index(drop=True)
    df_loco_unseen = df[df["category"] == loco_heldout_category].reset_index(drop=True)
    rng_l = random.Random(999)
    seen_idx = list(range(len(df_loco_seen)))
    rng_l.shuffle(seen_idx)
    split_pt = int(len(seen_idx) * 0.85)
    df_l_tr = df_loco_seen.iloc[seen_idx[:split_pt]].reset_index(drop=True)
    df_l_va = df_loco_seen.iloc[seen_idx[split_pt:]].reset_index(drop=True)

    dl_tr = encode_split_for_v2(df_l_tr, "loco_train", extractor, multi_txt, reranker, seed=401)
    dl_va = encode_split_for_v2(df_l_va, "loco_val", extractor, multi_txt, reranker, seed=402)
    dl_te = encode_split_for_v2(df_loco_unseen, f"loco_unseen_{loco_heldout_category}", extractor, multi_txt, reranker, seed=403)
    sc_loco = fit_domain_cue_scalers(
        np.concatenate([dl_tr["q_i1"], dl_tr["q_i2"]], axis=0),
        np.concatenate([dl_tr["q_t1"], dl_tr["q_t2"]], axis=0),
    )

    def _to_loco_t(d: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {
            "e_i1": torch.from_numpy(d["e_i1"]).to(device),
            "e_i2": torch.from_numpy(d["e_i2"]).to(device),
            "e_t1": torch.from_numpy(d["e_t1"]).to(device),
            "e_t2": torch.from_numpy(d["e_t2"]).to(device),
            "q_i1": torch.from_numpy(apply_domain_cue_scaler(d["q_i1"], sc_loco["img_mean"], sc_loco["img_scale"])).to(device),
            "q_i2": torch.from_numpy(apply_domain_cue_scaler(d["q_i2"], sc_loco["img_mean"], sc_loco["img_scale"])).to(device),
            "q_t1": torch.from_numpy(apply_domain_cue_scaler(d["q_t1"], sc_loco["txt_mean"], sc_loco["txt_scale"])).to(device),
            "q_t2": torch.from_numpy(apply_domain_cue_scaler(d["q_t2"], sc_loco["txt_mean"], sc_loco["txt_scale"])).to(device),
            "cross_feats": torch.from_numpy(d["cross_feats"]).to(device),
            "y": torch.from_numpy(d["y"]).to(device),
        }

    # Train v2 on 4 categories -> test zero-shot on held-out category
    loco_v2, loco_th, _ = fit_nampm_v2_model(dl_tr, dl_va, sc_loco, device=device, epochs=20)
    loco_v2_neural = eval_v2_split(loco_v2, _to_loco_t(dl_te), dl_te, loco_th, apply_verifier=False)
    loco_v2_full = eval_v2_split(loco_v2, _to_loco_t(dl_te), dl_te, loco_th, apply_verifier=True)

    # Also train OLD v1 NAMPM on the EXACT SAME 4 categories -> test zero-shot on held-out category for fair apples-to-apples LOCO comparison!
    tr_lt, va_lt, te_lt = _to_loco_t(dl_tr), _to_loco_t(dl_va), _to_loco_t(dl_te)
    loco_v1 = NAMPM(EMBED_DIM, 6, 256, dropout=0.30, use_quality_cues=True, use_cross_bridge=True).to(device)
    opt_v1 = torch.optim.AdamW(loco_v1.parameters(), lr=3e-4, weight_decay=3e-2)
    best_v1_auc, best_v1_st = 0.0, None
    for _ in range(14):
        loco_v1.train()
        perm = torch.randperm(len(tr_lt["y"]), device=device)
        for s in range(0, len(perm), 256):
            idx = perm[s : s + 256]
            o = loco_v1(
                tr_lt["e_i1"][idx], tr_lt["e_i2"][idx], tr_lt["e_t1"][idx], tr_lt["e_t2"][idx],
                tr_lt["q_i1"][idx], tr_lt["q_i2"][idx], tr_lt["q_t1"][idx], tr_lt["q_t2"][idx],
            )
            loss = F.binary_cross_entropy_with_logits(o["logit"], tr_lt["y"][idx])
            opt_v1.zero_grad()
            loss.backward()
            opt_v1.step()
        loco_v1.eval()
        with torch.inference_mode():
            vp = torch.sigmoid(
                loco_v1(
                    va_lt["e_i1"], va_lt["e_i2"], va_lt["e_t1"], va_lt["e_t2"],
                    va_lt["q_i1"], va_lt["q_i2"], va_lt["q_t1"], va_lt["q_t2"],
                )["logit"]
            ).cpu().numpy()
        auc_v1 = float(roc_auc_score(dl_va["y"], vp))
        if auc_v1 > best_v1_auc:
            best_v1_auc = auc_v1
            best_v1_st = {k: v.detach().cpu().clone() for k, v in loco_v1.state_dict().items()}
    loco_v1.load_state_dict(best_v1_st)
    loco_v1.eval()
    with torch.inference_mode():
        tp_v1 = torch.sigmoid(
            loco_v1(
                te_lt["e_i1"], te_lt["e_i2"], te_lt["e_t1"], te_lt["e_t2"],
                te_lt["q_i1"], te_lt["q_i2"], te_lt["q_t1"], te_lt["q_t2"],
            )["logit"]
        ).cpu().numpy()
    y_l = dl_te["y"].astype(int)
    pr_v1 = (tp_v1 >= 0.50).astype(int)
    sib_l = dl_te["tag"].astype(int) == 5
    hn_l = dl_te["tag"].astype(int) == 3
    loco_v1_metrics = {
        "auc": round(float(roc_auc_score(y_l, tp_v1)), 4),
        "f1": round(float(f1_score(y_l, pr_v1, zero_division=0)), 4),
        "precision": round(float(precision_score(y_l, pr_v1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_l, pr_v1, zero_division=0)), 4),
        "hard_neg_fpr": round(float(pr_v1[hn_l].mean()), 4) if hn_l.any() else 0.0,
        "sibling_neg_fpr": round(float(pr_v1[sib_l].mean()), 4) if sib_l.any() else 0.0,
        "ece": compute_ece(y_l, tp_v1),
    }

    # ------------------------------------------------------------------
    # C. 8-Domain Out-of-T0 Stress Benchmark (BEFORE v1 vs AFTER v2 Neural vs AFTER v2 Full)
    # ------------------------------------------------------------------
    ood_v1 = _score_ood_with_v1(extractor, multi_txt, device)
    ood_v2_neural = score_ood_with_v2(model_v2, vn_scalers, th_v2, multi_txt, reranker, device, use_verifier=False)
    ood_v2_full = score_ood_with_v2(model_v2, vn_scalers, th_v2, multi_txt, reranker, device, use_verifier=True)

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in {"probs", "raw_logits"}}

    report = {
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "device": device,
        "nampm_v2_params": int(sum(p.numel() for p in model_v2.parameters())),
        "nampm_v1_params": int(sum(p.numel() for p in loco_v1.parameters())),
        "threshold": float(th_v2),
        "temperature": round(float(temp_v2), 4),
        "vn_unseen_product_split": {
            "train": _clean(tr_m),
            "val": _clean(va_m),
            "unseen_test_neural": _clean(te_m_neural),
            "unseen_test_full": _clean(te_m_full),
        },
        "loco_unseen_category_benchmark": {
            "heldout_category": loco_heldout_category,
            "heldout_products": len(df_loco_unseen),
            "heldout_pairs": len(dl_te["y"]),
            "v1_old_nampm": loco_v1_metrics,
            "v2_new_neural": _clean(loco_v2_neural),
            "v2_new_full": _clean(loco_v2_full),
        },
        "ood_8domain_benchmark": {
            "v1_old_nampm": ood_v1["overall"],
            "v2_new_neural": ood_v2_neural["overall"],
            "v2_new_full": ood_v2_full["overall"],
            "v2_full_by_domain": ood_v2_full["by_domain"],
            "v2_full_errors": ood_v2_full["sample_errors"],
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "part4_generalization_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Part4] Saved report to {out_path}")
    print("  VN Unseen Test (v2 Full):", _clean(te_m_full))
    print(f"  LOCO ({loco_heldout_category}) v1 -> v2 Neural -> v2 Full:")
    print("    v1 Old   :", loco_v1_metrics)
    print("    v2 Neural:", _clean(loco_v2_neural))
    print("    v2 Full  :", _clean(loco_v2_full))
    print("  8-Domain OOD Benchmark v1 -> v2 Neural -> v2 Full:")
    print("    v1 Old   :", ood_v1["overall"])
    print("    v2 Neural:", ood_v2_neural["overall"])
    print("    v2 Full  :", ood_v2_full["overall"])
    return report


if __name__ == "__main__":
    run_train_and_loco_benchmark()
