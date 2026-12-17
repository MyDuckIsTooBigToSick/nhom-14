"""Download, audit, and prepare strict leak-free splits of ABO Multimodal Product Matching."""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset

from src.config import DATA_DIR, HF_DATASET_ID, MAX_TRAIN_PAIRS, SEED


def load_raw_abo() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, dict]:
    """Load Amazon Berkeley Objects (ABO) matching listings & pairs from Hugging Face.

    Returns:
      listings_train_df, pairs_train_df, listings_test_df, pairs_test_df,
      train_images_map, test_images_map
      where *_images_map maps (item_id, image_id) -> PIL.Image
    """
    print(f"[DataPrep] Loading dataset '{HF_DATASET_ID}' from Hugging Face...")
    ds_list_tr = load_dataset(HF_DATASET_ID, "listings", split="train")
    ds_pairs_tr = load_dataset(HF_DATASET_ID, "pairs", split="train")
    ds_list_te = load_dataset(HF_DATASET_ID, "listings", split="test")
    ds_pairs_te = load_dataset(HF_DATASET_ID, "pairs", split="test")

    train_images = {}
    train_meta_rows = []
    for row in ds_list_tr:
        iid = row["item_id"]
        if row["image_main"] is not None:
            train_images[(iid, row["image_main_id"])] = row["image_main"]
        if row["image_other"] is not None:
            train_images[(iid, row["image_other_id"])] = row["image_other"]
        train_meta_rows.append(
            {
                "item_id": iid,
                "item_name": row.get("item_name", ""),
                "brand": row.get("brand", ""),
                "color": row.get("color", ""),
                "product_type": row.get("product_type", ""),
                "text": row.get("text", ""),
                "image_main_id": row.get("image_main_id", ""),
                "image_other_id": row.get("image_other_id", ""),
                "has_main_img": row["image_main"] is not None,
                "has_other_img": row["image_other"] is not None,
            }
        )

    test_images = {}
    test_meta_rows = []
    for row in ds_list_te:
        iid = row["item_id"]
        if row["image_main"] is not None:
            test_images[(iid, row["image_main_id"])] = row["image_main"]
        if row["image_other"] is not None:
            test_images[(iid, row["image_other_id"])] = row["image_other"]
        test_meta_rows.append(
            {
                "item_id": iid,
                "item_name": row.get("item_name", ""),
                "brand": row.get("brand", ""),
                "color": row.get("color", ""),
                "product_type": row.get("product_type", ""),
                "text": row.get("text", ""),
                "image_main_id": row.get("image_main_id", ""),
                "image_other_id": row.get("image_other_id", ""),
                "has_main_img": row["image_main"] is not None,
                "has_other_img": row["image_other"] is not None,
            }
        )

    listings_tr_df = pd.DataFrame(train_meta_rows)
    listings_te_df = pd.DataFrame(test_meta_rows)
    pairs_tr_df = ds_pairs_tr.to_pandas()
    pairs_te_df = ds_pairs_te.to_pandas()

    return listings_tr_df, pairs_tr_df, listings_te_df, pairs_te_df, train_images, test_images


def audit_and_split(
    listings_tr_df: pd.DataFrame,
    pairs_tr_df: pd.DataFrame,
    listings_te_df: pd.DataFrame,
    pairs_te_df: pd.DataFrame,
    train_images: dict,
    test_images: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Audit missing values / schema integrity and create strict item-disjoint train/val/test splits."""
    rng = np.random.default_rng(SEED)

    # 1. Audit missing / null values
    def _audit_pairs(df: pd.DataFrame, img_map: dict, name: str) -> Tuple[pd.DataFrame, dict]:
        n_raw = len(df)
        null_left_txt = int(df["left_text"].isna().sum() + (df["left_text"].fillna("").str.strip() == "").sum())
        null_right_txt = int(df["right_text"].isna().sum() + (df["right_text"].fillna("").str.strip() == "").sum())
        null_label = int(df["label"].isna().sum())

        has_left_img = [
            (r.left_item_id, r.left_image_id) in img_map
            for r in df.itertuples(index=False)
        ]
        has_right_img = [
            (r.right_item_id, r.right_image_id) in img_map
            for r in df.itertuples(index=False)
        ]
        missing_img_rows = int(sum((not a) or (not b) for a, b in zip(has_left_img, has_right_img)))

        # Drop rows without valid label or missing image reference; keep empty text if any (fill with "")
        valid_mask = df["label"].notna().to_numpy() & np.array(has_left_img) & np.array(has_right_img)
        clean_df = df.loc[valid_mask].copy()
        clean_df["left_text"] = clean_df["left_text"].fillna("").astype(str)
        clean_df["right_text"] = clean_df["right_text"].fillna("").astype(str)
        clean_df["label"] = clean_df["label"].astype(int)

        stats = {
            "split_source": name,
            "raw_rows": n_raw,
            "valid_rows": int(len(clean_df)),
            "null_or_empty_left_text": null_left_txt,
            "null_or_empty_right_text": null_right_txt,
            "null_label": null_label,
            "missing_image_pairs": missing_img_rows,
            "positive_rate": float(clean_df["label"].mean()),
            "hardness_counts": {str(k): int(v) for k, v in clean_df["hardness"].value_counts().items()},
        }
        return clean_df, stats

    pairs_tr_clean, tr_audit = _audit_pairs(pairs_tr_df, train_images, "hf_train")
    pairs_te_clean, te_audit = _audit_pairs(pairs_te_df, test_images, "hf_test")

    # Verify and eliminate any item leakage between HF train and HF test
    hf_train_items = set(listings_tr_df["item_id"].unique())
    hf_test_items = set(listings_te_df["item_id"].unique())
    te_pair_items = set(pairs_te_clean["left_item_id"]) | set(pairs_te_clean["right_item_id"])
    raw_overlap_tr_te = len(hf_train_items & te_pair_items)
    if raw_overlap_tr_te > 0:
        print(f"[DataPrep] Detected {raw_overlap_tr_te} overlapping item_ids between raw HF train & test; excluding from train/val to guarantee zero leakage.")

    # 2. Strict item-disjoint split of HF train (excluding any test item) -> Train (75%) + Val (25%)
    all_tr_items = np.array(sorted(hf_train_items - te_pair_items))
    rng.shuffle(all_tr_items)
    n_val_items = int(len(all_tr_items) * 0.25)
    val_item_set = set(all_tr_items[:n_val_items])
    train_item_set = set(all_tr_items[n_val_items:])

    in_train = pairs_tr_clean["left_item_id"].isin(train_item_set) & pairs_tr_clean["right_item_id"].isin(train_item_set)
    in_val = pairs_tr_clean["left_item_id"].isin(val_item_set) & pairs_tr_clean["right_item_id"].isin(val_item_set)

    df_train_full = pairs_tr_clean.loc[in_train].copy()
    df_val_full = pairs_tr_clean.loc[in_val].copy()

    # Balance train and val cleanly (preserving hardness ratios among negatives)
    def _balance_pairs(df: pd.DataFrame, max_total: int, seed: int) -> pd.DataFrame:
        pos = df[df["label"] == 1]
        neg = df[df["label"] == 0]
        per_class = min(len(pos), len(neg), max_total // 2)
        pos_s = pos.sample(n=per_class, random_state=seed)
        neg_s = neg.sample(n=per_class, random_state=seed)
        out = pd.concat([pos_s, neg_s], ignore_index=True)
        return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df_train = _balance_pairs(df_train_full, MAX_TRAIN_PAIRS, SEED)
    df_val = _balance_pairs(df_val_full, 4000, SEED + 1)
    df_test = pairs_te_clean.reset_index(drop=True)

    # Final leakage verification
    tr_ids = set(df_train["left_item_id"]) | set(df_train["right_item_id"])
    va_ids = set(df_val["left_item_id"]) | set(df_val["right_item_id"])
    te_ids = set(df_test["left_item_id"]) | set(df_test["right_item_id"])
    assert len(tr_ids & va_ids) == 0, "Train/Val item leakage detected!"
    assert len(tr_ids & te_ids) == 0, "Train/Test item leakage detected!"
    assert len(va_ids & te_ids) == 0, "Val/Test item leakage detected!"

    top_types = Counter(listings_tr_df["product_type"].fillna("UNKNOWN")).most_common(12)

    eda_summary = {
        "dataset_id": HF_DATASET_ID,
        "total_listings_train_pool": int(len(listings_tr_df)),
        "total_listings_test_pool": int(len(listings_te_df)),
        "unique_product_types": int(listings_tr_df["product_type"].nunique()),
        "top_product_types": [{"product_type": k, "count": int(v)} for k, v in top_types],
        "hf_train_audit": tr_audit,
        "hf_test_audit": te_audit,
        "raw_overlap_detected_and_removed": int(raw_overlap_tr_te),
        "item_overlap_train_val": int(len(tr_ids & va_ids)),
        "item_overlap_train_test": int(len(tr_ids & te_ids)),
        "item_overlap_val_test": int(len(va_ids & te_ids)),
        "final_splits": {
            "train_pairs": int(len(df_train)),
            "train_pos_rate": float(df_train["label"].mean()),
            "train_unique_items": int(len(tr_ids)),
            "val_pairs": int(len(df_val)),
            "val_pos_rate": float(df_val["label"].mean()),
            "val_unique_items": int(len(va_ids)),
            "test_pairs": int(len(df_test)),
            "test_pos_rate": float(df_test["label"].mean()),
            "test_unique_items": int(len(te_ids)),
            "test_hardness_counts": {str(k): int(v) for k, v in df_test["hardness"].value_counts().items()},
        },
        "text_length_stats": {
            "left_text_mean_words": float(df_train["left_text"].str.split().str.len().mean()),
            "right_text_mean_words": float(df_train["right_text"].str.split().str.len().mean()),
            "test_left_mean_words": float(df_test["left_text"].str.split().str.len().mean()),
            "test_right_mean_words": float(df_test["right_text"].str.split().str.len().mean()),
        },
    }

    # Save splits metadata and EDA report
    df_train.to_parquet(DATA_DIR / "pairs_train.parquet", index=False)
    df_val.to_parquet(DATA_DIR / "pairs_val.parquet", index=False)
    df_test.to_parquet(DATA_DIR / "pairs_test.parquet", index=False)
    with open(DATA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    print(
        f"[DataPrep] Strict item-disjoint splits ready: "
        f"Train={len(df_train)} pairs ({len(tr_ids)} items) | "
        f"Val={len(df_val)} pairs ({len(va_ids)} items) | "
        f"Test={len(df_test)} pairs ({len(te_ids)} items)"
    )
    return df_train, df_val, df_test, eda_summary


if __name__ == "__main__":
    ltr, ptr, lte, pte, itr, ite = load_raw_abo()
    audit_and_split(ltr, ptr, lte, pte, itr, ite)
