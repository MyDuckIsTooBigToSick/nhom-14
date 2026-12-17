"""Build an Expanded Real Vietnamese Lazada Product Dataset (1,500+ Real Products, 3,000+ Real Images).

Downloads 300 real products per category (electronic, fashion, health_beauty, home_lifestyle,
babies_toys) from `trucmtnguyen/multimodal-product-reviews-lazada` using HTTP keep-alive pooling
for fast, reliable retrieval, preserving all original 200 items in `vn_lazada_pairs.parquet` intact.

Outputs:
  - data/vn_lazada/images/             (reuses existing images + adds newly downloaded real photos)
  - data/vn_lazada/vn_lazada_large.parquet  (1,500+ unique real Vietnamese products with 2 real views each)
"""

from __future__ import annotations

import io
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from PIL import Image
from requests.adapters import HTTPAdapter

from src.config import DATA_DIR, SEED

VN_REPO_ID = "trucmtnguyen/multimodal-product-reviews-lazada"
VN_CATEGORIES = ["electronic", "fashion", "health_beauty", "home_lifestyle", "babies_toys"]
VN_DIR = DATA_DIR / "vn_lazada"
VN_IMG_DIR = VN_DIR / "images"
OUT_PARQUET = VN_DIR / "vn_lazada_large.parquet"
CDN_BASE = f"https://huggingface.co/datasets/{VN_REPO_ID}/resolve/main/"


def _make_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=2)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "NAM-PM-Academic-Research/2.0"})
    return sess


def _rewrite_vn_seller_title(title: str, rng: random.Random) -> str:
    """Create a realistic cross-seller Vietnamese title variation (kept strictly for evaluation/augmentation)."""
    words = title.strip().split()
    if len(words) <= 4:
        return title
    keep = [w for w in words if rng.random() > 0.20]
    if len(keep) < 3:
        keep = words[: max(3, len(words) // 2)]
    prefixes = ["", "", "", "[Chính Hãng] ", "[Freeship] ", "Hàng mới "]
    return (rng.choice(prefixes) + " ".join(keep)).strip()


def build_large_vn_dataset(target_per_cat: int = 300) -> pd.DataFrame:
    VN_DIR.mkdir(parents=True, exist_ok=True)
    VN_IMG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Preserve existing 200 products first so every existing sample ID stays valid!
    existing_ids = set()
    existing_rows: List[Dict[str, Any]] = []
    old_pq = VN_DIR / "vn_lazada_pairs.parquet"
    if old_pq.exists():
        df_old = pd.read_parquet(old_pq)
        pos_old = df_old[df_old["label"] == 1].drop_duplicates(subset=["left_id"])
        for _, r in pos_old.iterrows():
            p1, p2 = Path(r["left_img"]), Path(r["right_img"])
            if p1.exists() and p2.exists():
                pid = str(r["left_id"])
                existing_ids.add(pid)
                existing_rows.append(
                    {
                        "product_id": pid,
                        "category": str(r["category"]),
                        "title": str(r["left_text"]),
                        "alt_title": str(r["right_text"]),
                        "img1": str(p1),
                        "img2": str(p2),
                    }
                )
    print(f"[LargeVN] Preserved {len(existing_rows)} existing real Lazada VN products.")

    # Count how many more we need per category
    per_cat_have: Dict[str, int] = {}
    for row in existing_rows:
        per_cat_have[row["category"]] = per_cat_have.get(row["category"], 0) + 1

    rng = random.Random(SEED + 7)
    candidates: List[Dict[str, Any]] = []

    for cat in VN_CATEGORIES:
        need = max(0, target_per_cat - per_cat_have.get(cat, 0))
        if need == 0:
            continue
        jp = hf_hub_download(repo_id=VN_REPO_ID, filename=f"{cat}.json", repo_type="dataset")
        with open(jp, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw if isinstance(raw, list) else list(raw.values())
        rng.shuffle(items)

        added = 0
        for it in items:
            pid = str(it.get("product_id") or "").strip()
            if not pid or pid in existing_ids:
                continue
            pinfo = it.get("product_information") or {}
            title = str(pinfo.get("product_info") or "").strip()
            imgs = pinfo.get("product_images") or []
            if len(title) < 12 or len(imgs) < 2:
                continue
            existing_ids.add(pid)
            candidates.append(
                {
                    "product_id": pid,
                    "category": cat,
                    "title": title,
                    "img1_remote": str(imgs[0]),
                    "img2_remote": str(imgs[1]),
                }
            )
            added += 1
            if added >= need + 25:  # small buffer for any broken remote image
                break

    print(f"[LargeVN] Downloading 2 real images each for {len(candidates)} additional VN Lazada products...")
    sess = _make_session()

    def _download_pair(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        f1 = VN_IMG_DIR / f"{item['category']}__{item['product_id']}_1.jpg"
        f2 = VN_IMG_DIR / f"{item['category']}__{item['product_id']}_2.jpg"
        try:
            if not f1.exists():
                r1 = sess.get(CDN_BASE + item["img1_remote"].lstrip("/"), timeout=12)
                if r1.status_code != 200:
                    return None
                im1 = Image.open(io.BytesIO(r1.content)).convert("RGB")
                im1.thumbnail((320, 320), Image.Resampling.LANCZOS)
                im1.save(f1, format="JPEG", quality=88)
            if not f2.exists():
                r2 = sess.get(CDN_BASE + item["img2_remote"].lstrip("/"), timeout=12)
                if r2.status_code != 200:
                    return None
                im2 = Image.open(io.BytesIO(r2.content)).convert("RGB")
                im2.thumbnail((320, 320), Image.Resampling.LANCZOS)
                im2.save(f2, format="JPEG", quality=88)
            local_rng = random.Random(hash(item["product_id"]) & 0xFFFFFFFF)
            return {
                "product_id": item["product_id"],
                "category": item["category"],
                "title": item["title"],
                "alt_title": _rewrite_vn_seller_title(item["title"], local_rng),
                "img1": str(f1),
                "img2": str(f2),
            }
        except Exception:
            return None

    fetched_by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in VN_CATEGORIES}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_download_pair, item) for item in candidates]
        for fut in as_completed(futs):
            res = fut.result()
            done_cnt += 1
            if res is not None:
                fetched_by_cat[res["category"]].append(res)
            if done_cnt % 250 == 0:
                got = sum(len(v) for v in fetched_by_cat.values())
                print(f"  [LargeVN] Progress {done_cnt}/{len(candidates)} checked -> {got} valid new products...")

    final_rows = list(existing_rows)
    for cat in VN_CATEGORIES:
        need = max(0, target_per_cat - per_cat_have.get(cat, 0))
        final_rows.extend(fetched_by_cat[cat][:need])

    df_out = pd.DataFrame(final_rows).drop_duplicates(subset=["product_id"]).reset_index(drop=True)
    df_out.to_parquet(OUT_PARQUET, index=False)
    elapsed = time.perf_counter() - t0
    print(f"[LargeVN] Saved {len(df_out)} real Vietnamese Lazada products to {OUT_PARQUET} in {elapsed:.1f}s")
    print("[LargeVN] Category breakdown:", df_out["category"].value_counts().to_dict())
    return df_out


if __name__ == "__main__":
    build_large_vn_dataset(target_per_cat=300)
