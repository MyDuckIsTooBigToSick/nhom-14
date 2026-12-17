"""Zero-Shot Cross-Lingual & Cross-Platform Evaluation on Real Vietnamese Lazada (2024) Products.

Downloads a balanced subset of real Vietnamese Lazada products (electronic, fashion,
health_beauty, home_lifestyle, babies_toys) from `trucmtnguyen/multimodal-product-reviews-lazada`,
encodes Vietnamese product titles using `sentence-transformers/clip-ViT-B-32-multilingual-v1`
(which projects Vietnamese into the exact 512-dim CLIP ViT-B/32 space!) and Lazada product
images using `openai/clip-vit-base-patch32`, then evaluates our trained Naive Fusion vs.
NAM-PM directly on real Vietnamese e-commerce data under clean & noisy conditions!
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.config import CHECKPOINT_DIR, CLIP_MODEL_NAME, DATA_DIR, EMBED_DIM, RESULTS_DIR, SEED
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NaiveMultimodalMatcher
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
)

VN_REPO_ID = "trucmtnguyen/multimodal-product-reviews-lazada"
MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
VN_CATEGORIES = ["electronic", "fashion", "health_beauty", "home_lifestyle", "babies_toys"]
VN_DIR = DATA_DIR / "vn_lazada"
VN_IMG_DIR = VN_DIR / "images"


def _rewrite_vn_seller_title(title: str, rng: random.Random) -> str:
    """Simulate a second Shopee/Lazada seller writing the same Vietnamese product title."""
    words = title.strip().split()
    if len(words) <= 4:
        return title
    # Randomly drop 15-30% non-critical words or add typical Vietnamese marketplace prefix/suffix
    keep = [w for w in words if rng.random() > 0.22]
    if len(keep) < 3:
        keep = words[: max(3, len(words) // 2)]
    prefixes = ["", "", "[Chính Hãng] ", "[Freeship] ", "Mẫu mới "]
    return (rng.choice(prefixes) + " ".join(keep)).strip()


def _corrupt_vn_spam(title: str, rng: random.Random) -> str:
    words = title.strip().split()
    keep_k = max(2, int(len(words) * 0.45))
    spam = rng.choices(VN_SPAM_KEYWORDS, k=4)
    return " ".join(spam[:2] + words[:keep_k] + spam[2:])


def download_vn_lazada_subset(per_category: int = 40) -> pd.DataFrame:
    """Download ~200 real Vietnamese Lazada products (2 real images each) -> 400 matching pairs."""
    VN_DIR.mkdir(parents=True, exist_ok=True)
    VN_IMG_DIR.mkdir(parents=True, exist_ok=True)
    cache_pairs = VN_DIR / "vn_lazada_pairs.parquet"
    if cache_pairs.exists():
        df_existing = pd.read_parquet(cache_pairs)
        if len(df_existing) >= 200:
            print(f"[VNLazada] Loaded cached {len(df_existing)} Vietnamese Lazada pairs.")
            return df_existing

    rng = random.Random(SEED)
    products: List[Dict] = []

    print(f"[VNLazada] Downloading metadata JSONs from '{VN_REPO_ID}'...")
    for cat in VN_CATEGORIES:
        json_path = hf_hub_download(repo_id=VN_REPO_ID, filename=f"{cat}.json", repo_type="dataset")
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw if isinstance(raw, list) else list(raw.values())
        rng.shuffle(items)

        valid_cat = []
        for item in items:
            pinfo = item.get("product_information") or {}
            title = str(pinfo.get("product_info") or "").strip()
            imgs = pinfo.get("product_images") or []
            pid = str(item.get("product_id") or "")
            if pid and len(title) >= 12 and len(imgs) >= 2:
                valid_cat.append(
                    {
                        "product_id": pid,
                        "category": cat,
                        "title": title,
                        "img1_remote": imgs[0],
                        "img2_remote": imgs[1],
                    }
                )
            if len(valid_cat) >= per_category + 15:
                break
        products.extend(valid_cat)

    print(f"[VNLazada] Fetching 2 real Lazada images for {len(products)} candidate Vietnamese products...")

    def _fetch_one(prod: Dict) -> Dict | None:
        try:
            p1 = hf_hub_download(repo_id=VN_REPO_ID, filename=prod["img1_remote"], repo_type="dataset")
            p2 = hf_hub_download(repo_id=VN_REPO_ID, filename=prod["img2_remote"], repo_type="dataset")
            im1 = Image.open(p1).convert("RGB")
            im2 = Image.open(p2).convert("RGB")
            im1.thumbnail((320, 320))
            im2.thumbnail((320, 320))
            f1 = VN_IMG_DIR / f"{prod['category']}__{prod['product_id']}_1.jpg"
            f2 = VN_IMG_DIR / f"{prod['category']}__{prod['product_id']}_2.jpg"
            im1.save(f1, quality=90)
            im2.save(f2, quality=90)
            return {
                "product_id": prod["product_id"],
                "category": prod["category"],
                "title": prod["title"],
                "img1_path": str(f1),
                "img2_path": str(f2),
            }
        except Exception:
            return None

    ready: List[Dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, p) for p in products]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                ready.append(res)

    # Keep up to per_category per category
    by_cat: Dict[str, List[Dict]] = {c: [] for c in VN_CATEGORIES}
    for r in ready:
        if len(by_cat[r["category"]]) < per_category:
            by_cat[r["category"]].append(r)

    final_prods = [p for c in VN_CATEGORIES for p in by_cat[c]]
    print(f"[VNLazada] Successfully downloaded {len(final_prods)} Vietnamese Lazada products across 5 categories.")

    # Build balanced pairs: 1 positive pair + 1 hard same-category negative pair per product
    pair_rows = []
    for cat in VN_CATEGORIES:
        cat_list = by_cat[cat]
        if len(cat_list) < 2:
            continue
        for idx, p in enumerate(cat_list):
            # Positive pair: two real Lazada photos of the same product + seller-varied VN title
            pair_rows.append(
                {
                    "category": cat,
                    "left_id": p["product_id"],
                    "right_id": p["product_id"],
                    "left_img": p["img1_path"],
                    "right_img": p["img2_path"],
                    "left_text": p["title"],
                    "right_text": _rewrite_vn_seller_title(p["title"], rng),
                    "label": 1,
                    "hardness": "same_product_vn",
                }
            )
            # Hard Negative pair: different product from the EXACT SAME Vietnamese Lazada category
            neg_idx = (idx + rng.randint(1, len(cat_list) - 1)) % len(cat_list)
            q = cat_list[neg_idx]
            pair_rows.append(
                {
                    "category": cat,
                    "left_id": p["product_id"],
                    "right_id": q["product_id"],
                    "left_img": p["img1_path"],
                    "right_img": q["img1_path"],
                    "left_text": p["title"],
                    "right_text": q["title"],
                    "label": 0,
                    "hardness": "same_category_neg_vn",
                }
            )

    df_pairs = pd.DataFrame(pair_rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df_pairs.to_parquet(cache_pairs, index=False)
    print(f"[VNLazada] Built {len(df_pairs)} Vietnamese Lazada matching pairs -> {cache_pairs}")
    return df_pairs


@torch.inference_mode()
def evaluate_vn_lazada() -> pd.DataFrame:
    df = download_vn_lazada_subset(per_category=40)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[VNLazada] Loading CLIP Visual ({CLIP_MODEL_NAME}) + Multilingual Vietnamese Text ({MULTILINGUAL_TEXT_MODEL})...")
    clip_vis = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=device)
    multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=device)

    scalers = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
    img_mean, img_scale = scalers["img_mean"], scalers["img_scale"]
    txt_mean, txt_scale = scalers["txt_mean"], scalers["txt_scale"]

    naive_ckpt = torch.load(CHECKPOINT_DIR / "M4_Naive_Fusion.pt", map_location=device, weights_only=False)
    naive_model = NaiveMultimodalMatcher(EMBED_DIM, 384).to(device)
    naive_model.load_state_dict(naive_ckpt["state_dict"])
    naive_model.eval()
    naive_th = float(naive_ckpt["threshold"])

    naive_aug_ckpt = torch.load(CHECKPOINT_DIR / "M4b_Naive_Fusion_NoiseAug.pt", map_location=device, weights_only=False)
    naive_aug_model = NaiveMultimodalMatcher(EMBED_DIM, 384).to(device)
    naive_aug_model.load_state_dict(naive_aug_ckpt["state_dict"])
    naive_aug_model.eval()
    naive_aug_th = float(naive_aug_ckpt["threshold"])

    nampm_ckpt = torch.load(CHECKPOINT_DIR / "M7_NAM_PM_Full.pt", map_location=device, weights_only=False)
    nampm_model = NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True).to(device)
    nampm_model.load_state_dict(nampm_ckpt["state_dict"])
    nampm_model.eval()
    nampm_th = float(nampm_ckpt["threshold"])

    def _encode_vn_texts(texts: List[str]) -> np.ndarray:
        safe = [t if (t and t.strip()) else " " for t in texts]
        embs = multi_txt.encode(safe, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return embs.astype(np.float32)

    scenarios = [
        ("vn_clean", "Lazada VN Sạch (Zero-shot)"),
        ("vn_img_banner", "Lazada VN + Banner Shopee/LazMall (100%)"),
        ("vn_img_blur", "Lazada VN + Ảnh mờ/nhiễu (100%)"),
        ("vn_img_missing", "Lazada VN + Mất ảnh (100%)"),
        ("vn_txt_spam", "Lazada VN + Spam SEO tiếng Việt (100%)"),
        ("vn_txt_missing", "Lazada VN + Thiếu tiêu đề tiếng Việt (100%)"),
        ("vn_mixed_50", "Lazada VN + Nhiễu hỗn hợp TMĐT (50%)"),
    ]

    imgs_l = [Image.open(p).convert("RGB") for p in df["left_img"]]
    imgs_r_clean = [Image.open(p).convert("RGB") for p in df["right_img"]]
    txts_l = df["left_text"].tolist()
    txts_r_clean = df["right_text"].tolist()
    y_true = df["label"].to_numpy(dtype=int)

    e_i1 = clip_vis.encode_images(imgs_l, batch_size=64)
    q_i1 = (np.stack([compute_image_quality_cues(im) for im in imgs_l]) - img_mean) / img_scale
    e_t1 = _encode_vn_texts(txts_l)
    q_t1 = (np.stack([compute_text_quality_cues(t) for t in txts_l]) - txt_mean) / txt_scale

    rows = []
    for sc_key, sc_label in scenarios:
        rng = random.Random(SEED + hash(sc_key) % 10000)
        imgs_r = []
        txts_r = []
        for im, t in zip(imgs_r_clean, txts_r_clean):
            if sc_key == "vn_clean":
                imgs_r.append(im)
                txts_r.append(t)
            elif sc_key == "vn_img_banner":
                c_im, _ = corrupt_image(im, rng, mode="banner", severity=0.85)
                imgs_r.append(c_im)
                txts_r.append(t)
            elif sc_key == "vn_img_blur":
                c_im, _ = corrupt_image(im, rng, mode="blur", severity=0.85)
                imgs_r.append(c_im)
                txts_r.append(t)
            elif sc_key == "vn_img_missing":
                c_im, _ = corrupt_image(im, rng, mode="missing", severity=1.0)
                imgs_r.append(c_im)
                txts_r.append(t)
            elif sc_key == "vn_txt_spam":
                imgs_r.append(im)
                txts_r.append(_corrupt_vn_spam(t, rng))
            elif sc_key == "vn_txt_missing":
                imgs_r.append(im)
                txts_r.append("")
            elif sc_key == "vn_mixed_50":
                roll = rng.random()
                if roll < 0.25:
                    c_im, _ = corrupt_image(im, rng, mode="mixed", severity=0.85)
                    imgs_r.append(c_im)
                    txts_r.append(t)
                elif roll < 0.50:
                    imgs_r.append(im)
                    txts_r.append(_corrupt_vn_spam(t, rng) if rng.random() < 0.6 else corrupt_text(t, rng, mode="drop", severity=0.85)[0])
                else:
                    imgs_r.append(im)
                    txts_r.append(t)

        e_i2 = clip_vis.encode_images(imgs_r, batch_size=64)
        q_i2 = (np.stack([compute_image_quality_cues(im) for im in imgs_r]) - img_mean) / img_scale
        e_t2 = _encode_vn_texts(txts_r)
        q_t2 = (np.stack([compute_text_quality_cues(t) for t in txts_r]) - txt_mean) / txt_scale

        t_args = [
            torch.from_numpy(x.astype(np.float32)).to(device)
            for x in [e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2]
        ]

        for mname, mdl, th in [
            ("M4_Naive_Fusion", naive_model, naive_th),
            ("M4b_Naive_Fusion_NoiseAug", naive_aug_model, naive_aug_th),
            ("M7_NAM_PM_Full", nampm_model, nampm_th),
        ]:
            out = mdl(*t_args)
            probs = torch.sigmoid(out["logit"]).cpu().numpy()
            preds = (probs >= th).astype(int)
            rows.append(
                {
                    "scenario": sc_key,
                    "scenario_label": sc_label,
                    "model": mname,
                    "f1": float(f1_score(y_true, preds, zero_division=0)),
                    "accuracy": float(accuracy_score(y_true, preds)),
                    "roc_auc": float(roc_auc_score(y_true, probs)),
                    "mean_g_img": float(out["g_img"].cpu().numpy().mean()),
                    "mean_g_txt": float(out["g_txt"].cpu().numpy().mean()),
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "vn_lazada_zeroshot_benchmark.csv", index=False)
    print("\n=== Real Vietnamese Lazada (2024) Zero-Shot Generalization Results ===")
    piv = res_df.pivot(index="scenario_label", columns="model", values="f1")
    print(piv.round(4).to_string())
    return res_df


if __name__ == "__main__":
    evaluate_vn_lazada()
