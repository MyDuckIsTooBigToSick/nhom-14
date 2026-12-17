"""Production-grade FastAPI Workbench Backend for NAM-PM (Shopee / Lazada Vietnam).

Provides:
  1. Two-Stage 1-to-Many Real Catalog Search (Stage 1: CLIP 512D cosine retrieval ->
     Stage 2: Batched NAM-PM QCA-Gate re-ranking) across 200 real Lazada VN 2024 items
     + any live items captured via the Chrome/Edge Extension.
  2. 1-vs-1 QCA-Gate Pairwise Diagnostic Lab (NAM-PM vs Naive Fusion + 12 quality cues).
  3. Live Chrome/Edge Extension Bridge (/api/clips) to ingest real Shopee/Lazada tabs
     directly without screenshotting or manual copy-paste.
  4. Serves the unslopped Web UI from `web_ui/`.
"""

from __future__ import annotations

import base64
import io
import json
import random
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from src.attribute_verifier import apply_sku_calibration, verify_sku_consistency
from src.cluster_engine import (
    build_realistic_benchmark_batch,
    build_sample_csv_bytes,
    export_clusters_csv_bytes,
    parse_price_vnd,
    parse_uploaded_table,
    run_multimodal_clustering,
)
from src.config import (
    CHECKPOINT_DIR,
    CLIP_MODEL_NAME,
    DATA_DIR,
    EMBED_DIM,
    ROOT_DIR,
)
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NaiveMultimodalMatcher
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    make_missing_image,
)

WEB_UI_DIR = ROOT_DIR / "web_ui"
VN_DIR = DATA_DIR / "vn_lazada"
VN_IMG_DIR = VN_DIR / "images"
CLIPPED_DIR = DATA_DIR / "clipped_items"
CLIPPED_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_JSON = CLIPPED_DIR / "clips.json"
CATALOG_CACHE = VN_DIR / "workbench_catalog_large_index.npz"
LARGE_PARQUET = VN_DIR / "vn_lazada_large.parquet"
MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

CATEGORY_LABELS = {
    "home_lifestyle": "Nhà cửa & Đời sống",
    "health_beauty": "Sức khỏe & Sắc đẹp",
    "electronic": "Điện tử & Phụ kiện",
    "fashion": "Thời trang",
    "babies_toys": "Mẹ & Bé",
    "extension_clip": "Lưu từ trình duyệt",
}


def _img_to_data_url(img: Image.Image, max_side: int = 440) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_data_url_or_fetch(image_data: Optional[str], image_url: Optional[str]) -> Optional[Image.Image]:
    if image_data:
        try:
            raw = image_data.split(",", 1)[1] if "," in image_data else image_data
            return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        except Exception:
            pass
    if image_url and image_url.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(
                image_url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    ),
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except Exception:
            pass
    return None


def _apply_noise_text(text: str, mode: str, rng: random.Random) -> str:
    if mode == "clean":
        return text
    if mode == "spam":
        if not text:
            return " ".join(rng.sample(VN_SPAM_KEYWORDS, k=2))
        tags = rng.sample(VN_SPAM_KEYWORDS, k=2)
        return f"[{tags[0].upper()}] {text} {tags[1]}"
    out, _ = corrupt_text(text, rng, mode=mode, severity=0.85)
    return out


def _format_cues(qi: np.ndarray, qt: np.ndarray) -> Dict[str, Any]:
    return {
        "image": {
            "missing": bool(qi[0] > 0.5),
            "sharpness": round(float(qi[1]), 3),
            "contrast": round(float(qi[2]), 3),
            "border_saturation": round(float(qi[3]), 3),
            "extreme_pixels": round(float(qi[4]), 3),
            "entropy": round(float(qi[5]), 3),
        },
        "text": {
            "missing": bool(qt[0] > 0.5),
            "word_norm": round(float(qt[1]), 3),
            "char_norm": round(float(qt[2]), 3),
            "spam_ratio": round(float(qt[3]), 3),
            "digit_ratio": round(float(qt[4]), 3),
            "vocab_diversity": round(float(qt[5]), 3),
        },
    }


class WorkbenchEngine:
    """Holds live CLIP/Multilingual encoders, NAM-PM + Naive models, and the 200-item VN catalog."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=self.device)
        try:
            self.multi_txt = SentenceTransformer(
                MULTILINGUAL_TEXT_MODEL, device=self.device, local_files_only=True
            )
            self.multilingual_active = True
        except Exception:
            try:
                self.multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=self.device)
                self.multilingual_active = True
            except Exception:
                self.multi_txt = None
                self.multilingual_active = False

        scalers = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
        self.img_mean = scalers["img_mean"].astype(np.float32)
        self.img_scale = scalers["img_scale"].astype(np.float32)
        self.txt_mean = scalers["txt_mean"].astype(np.float32)
        self.txt_scale = scalers["txt_scale"].astype(np.float32)

        naive_vn = CHECKPOINT_DIR / "M4_Naive_VN.pt"
        nampm_vn = CHECKPOINT_DIR / "M7_NAM_PM_VN.pt"
        self.mu_txt: Optional[np.ndarray] = None
        self.vn_adapted = False

        if self.multilingual_active and nampm_vn.exists() and naive_vn.exists():
            naive_ckpt = torch.load(naive_vn, map_location=self.device, weights_only=False)
            nampm_ckpt = torch.load(nampm_vn, map_location=self.device, weights_only=False)
            self.mu_txt = np.asarray(nampm_ckpt["mu_txt"], dtype=np.float32)
            self.vn_adapted = True
            self.naive_th = max(0.50, float(naive_ckpt["threshold"]))
            self.nampm_th = max(0.50, float(nampm_ckpt["threshold"]))
            print(f"[Workbench] Loaded VN Domain-Adapted NAM-PM (AUC={nampm_ckpt.get('val_auc', 0):.4f}, th={self.nampm_th:.2f})")
        else:
            naive_ckpt = torch.load(CHECKPOINT_DIR / "M4_Naive_Fusion.pt", map_location=self.device, weights_only=False)
            nampm_ckpt = torch.load(CHECKPOINT_DIR / "M7_NAM_PM_Full.pt", map_location=self.device, weights_only=False)
            self.naive_th = float(naive_ckpt["threshold"])
            self.nampm_th = float(nampm_ckpt["threshold"])

        self.naive_model = NaiveMultimodalMatcher(EMBED_DIM, 384).to(self.device)
        self.naive_model.load_state_dict(naive_ckpt["state_dict"])
        self.naive_model.eval()

        self.nampm_model = NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True).to(self.device)
        self.nampm_model.load_state_dict(nampm_ckpt["state_dict"])
        self.nampm_model.eval()

        # Catalog storage
        self.catalog_items: List[Dict[str, Any]] = []
        self.cat_e_img: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.cat_e_txt: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.cat_q_img: np.ndarray = np.zeros((0, 6), dtype=np.float32)
        self.cat_q_txt: np.ndarray = np.zeros((0, 6), dtype=np.float32)
        self._load_or_build_catalog()

        # Live clips from Chrome/Edge Extension (also indexed into catalog on restart)
        self.clips: List[Dict[str, Any]] = self._load_clips()
        self._index_existing_clips()
        self.active_pair: Dict[str, Optional[str]] = {"A": None, "B": None}
        self.active_target: Optional[Dict[str, Any]] = self.clips[0] if self.clips else None
        self.last_scan: Optional[Dict[str, Any]] = None
        self.last_cluster_export: List[Dict[str, Any]] = []

    def _center_txt(self, vecs: np.ndarray) -> np.ndarray:
        if self.mu_txt is None:
            return vecs.astype(np.float32)
        c = vecs - self.mu_txt
        norms = np.linalg.norm(c, axis=-1, keepdims=True)
        return np.where(norms > 1e-8, c / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

    @torch.inference_mode()
    def encode_single(self, img: Image.Image, text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e_i = self.extractor.encode_images([img])[0].astype(np.float32)
        clean_t = (text or "").strip()
        if self.multi_txt is not None:
            if not clean_t:
                e_t = np.zeros((EMBED_DIM,), dtype=np.float32)
            else:
                raw_t = self.multi_txt.encode(
                    [clean_t], normalize_embeddings=True, convert_to_numpy=True
                )[0].astype(np.float32)
                e_t = self._center_txt(raw_t)
        else:
            e_t = self.extractor.encode_texts([clean_t])[0].astype(np.float32)
        q_i = compute_image_quality_cues(img).astype(np.float32)
        q_t = compute_text_quality_cues(clean_t).astype(np.float32)
        return e_i, e_t, q_i, q_t

    def _scale_q_img(self, q: np.ndarray) -> np.ndarray:
        return (q - self.img_mean) / self.img_scale

    def _scale_q_txt(self, q: np.ndarray) -> np.ndarray:
        return (q - self.txt_mean) / self.txt_scale

    def _load_or_build_catalog(self) -> None:
        items: List[Dict[str, Any]] = []
        valid_rows = []

        def _resolve_vn_img(raw_p: Any) -> Path:
            p = Path(str(raw_p))
            if p.exists():
                return p
            return VN_IMG_DIR / p.name

        if LARGE_PARQUET.exists():
            df = pd.read_parquet(LARGE_PARQUET)
            for _, r in df.iterrows():
                l_path = _resolve_vn_img(r["img1"])
                r_path = _resolve_vn_img(r["img2"])
                if not l_path.exists():
                    continue
                cat = str(r["category"])
                item_id = f"vn_{r['product_id']}"
                items.append(
                    {
                        "id": item_id,
                        "raw_id": str(r["product_id"]),
                        "title": str(r["title"]),
                        "alt_title": str(r["alt_title"]),
                        "category": cat,
                        "category_label": CATEGORY_LABELS.get(cat, cat),
                        "image_url": f"/catalog-img/{l_path.name}",
                        "alt_image_url": f"/catalog-img/{r_path.name}" if r_path.exists() else f"/catalog-img/{l_path.name}",
                        "image_path": str(l_path),
                        "alt_image_path": str(r_path) if r_path.exists() else str(l_path),
                        "source": "Lazada VN",
                    }
                )
                valid_rows.append((l_path, str(r["title"])))
        else:
            parquet = VN_DIR / "vn_lazada_pairs.parquet"
            if not parquet.exists():
                return
            df = pd.read_parquet(parquet)
            pos = df[df["label"] == 1].drop_duplicates(subset=["left_id"]).reset_index(drop=True)
            for _, r in pos.iterrows():
                l_path = _resolve_vn_img(r["left_img"])
                r_path = _resolve_vn_img(r["right_img"])
                if not l_path.exists():
                    continue
                cat = str(r["category"])
                item_id = f"vn_{r['left_id']}"
                items.append(
                    {
                        "id": item_id,
                        "raw_id": str(r["left_id"]),
                        "title": str(r["left_text"]),
                        "alt_title": str(r["right_text"]),
                        "category": cat,
                        "category_label": CATEGORY_LABELS.get(cat, cat),
                        "image_url": f"/catalog-img/{l_path.name}",
                        "alt_image_url": f"/catalog-img/{r_path.name}" if r_path.exists() else f"/catalog-img/{l_path.name}",
                        "image_path": str(l_path),
                        "alt_image_path": str(r_path) if r_path.exists() else str(l_path),
                        "source": "Lazada VN",
                    }
                )
                valid_rows.append((l_path, str(r["left_text"])))

        self.catalog_items = items
        cache_ok = False
        if CATALOG_CACHE.exists():
            try:
                z = np.load(CATALOG_CACHE, allow_pickle=False)
                if (
                    z["e_img"].shape[0] == len(items)
                    and int(z["multilingual"][0]) == (1 if self.multilingual_active else 0)
                    and "vn_adapted" in z.files
                    and int(z["vn_adapted"][0]) == (1 if self.vn_adapted else 0)
                ):
                    self.cat_e_img = z["e_img"].astype(np.float32)
                    self.cat_e_txt = z["e_txt"].astype(np.float32)
                    self.cat_q_img = z["q_img"].astype(np.float32)
                    self.cat_q_txt = z["q_txt"].astype(np.float32)
                    cache_ok = True
            except Exception:
                cache_ok = False

        if not cache_ok and items:
            print(f"[Workbench] Indexing {len(items)} real Lazada VN products on {self.device}...")
            imgs = [Image.open(p).convert("RGB") for p, _ in valid_rows]
            txts = [t for _, t in valid_rows]
            e_img = self.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
            if self.multi_txt is not None:
                raw_t = self.multi_txt.encode(
                    txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
                ).astype(np.float32)
                e_txt = self._center_txt(raw_t)
            else:
                e_txt = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
            q_img = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
            q_txt = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)
            self.cat_e_img, self.cat_e_txt, self.cat_q_img, self.cat_q_txt = e_img, e_txt, q_img, q_txt
            np.savez_compressed(
                CATALOG_CACHE,
                e_img=e_img,
                e_txt=e_txt,
                q_img=q_img,
                q_txt=q_txt,
                multilingual=np.array([1 if self.multilingual_active else 0], dtype=np.int32),
                vn_adapted=np.array([1 if self.vn_adapted else 0], dtype=np.int32),
            )
            print("[Workbench] Saved Lazada VN catalog index cache.")

    def _index_existing_clips(self) -> None:
        for item in self.clips:
            try:
                im = Image.open(item["image_path"]).convert("RGB")
                e_i, e_t, q_i, q_t = self.encode_single(im, item["title"])
                self.catalog_items.append(
                    {
                        "id": item["id"],
                        "raw_id": item["id"],
                        "title": item["title"],
                        "alt_title": item["title"],
                        "category": "extension_clip",
                        "category_label": item["source"],
                        "image_url": item["image_url"],
                        "alt_image_url": item["image_url"],
                        "image_path": item["image_path"],
                        "alt_image_path": item["image_path"],
                        "source": item["source"],
                        "price": item.get("price", ""),
                        "page_url": item.get("page_url", ""),
                        "variants": item.get("variants") or [],
                    }
                )
                self.cat_e_img = np.vstack([self.cat_e_img, e_i[None, :]]) if len(self.cat_e_img) else e_i[None, :]
                self.cat_e_txt = np.vstack([self.cat_e_txt, e_t[None, :]]) if len(self.cat_e_txt) else e_t[None, :]
                self.cat_q_img = np.vstack([self.cat_q_img, q_i[None, :]]) if len(self.cat_q_img) else q_i[None, :]
                self.cat_q_txt = np.vstack([self.cat_q_txt, q_t[None, :]]) if len(self.cat_q_txt) else q_t[None, :]
            except Exception:
                continue

    def _load_clips(self) -> List[Dict[str, Any]]:
        if not CLIPS_JSON.exists():
            return []
        try:
            data = json.loads(CLIPS_JSON.read_text(encoding="utf-8"))
            return [c for c in data if Path(c.get("image_path", "")).exists()]
        except Exception:
            return []

    def _save_clips(self) -> None:
        CLIPS_JSON.write_text(json.dumps(self.clips, indent=2, ensure_ascii=False), encoding="utf-8")

    def add_clip(
        self,
        title: str,
        img: Image.Image,
        price: str = "",
        source: str = "Shopee / Lazada",
        page_url: str = "",
        variants: Optional[List[str]] = None,
        add_to_catalog: bool = True,
    ) -> Dict[str, Any]:
        clean_title = (title or "Sản phẩm chưa có tiêu đề").strip()
        clean_url = (page_url or "").strip()
        clean_price = (price or "").strip()
        clean_source = (source or "Trình duyệt").strip()
        clean_variants = [str(v).strip() for v in (variants or []) if str(v).strip()][:20]

        # Deduplicate exact same (title, page_url) clip so repeated clicks don't self-match!
        existing = next(
            (
                c for c in self.clips
                if c["title"].strip().lower() == clean_title.lower()
                and (not clean_url or c.get("page_url", "") == clean_url)
            ),
            None,
        )
        if existing is not None:
            if clean_price:
                existing["price"] = clean_price
            if clean_variants:
                existing["variants"] = clean_variants
            existing["timestamp"] = datetime.now().strftime("%H:%M:%S · %d/%m")
            self._save_clips()
            for cat_it in self.catalog_items:
                if cat_it["id"] == existing["id"]:
                    if clean_price:
                        cat_it["price"] = clean_price
                    if clean_variants:
                        cat_it["variants"] = clean_variants
            return existing

        cid = f"clip_{uuid.uuid4().hex[:8]}"
        fname = f"{cid}.jpg"
        fpath = CLIPPED_DIR / fname
        im_save = img.convert("RGB").copy()
        im_save.thumbnail((640, 640), Image.Resampling.LANCZOS)
        im_save.save(fpath, format="JPEG", quality=90)

        item = {
            "id": cid,
            "title": clean_title,
            "price": clean_price,
            "source": clean_source,
            "page_url": clean_url,
            "variants": clean_variants,
            "image_url": f"/clipped-img/{fname}",
            "image_path": str(fpath),
            "category": "extension_clip",
            "category_label": CATEGORY_LABELS["extension_clip"],
            "timestamp": datetime.now().strftime("%H:%M:%S · %d/%m"),
        }
        self.clips.insert(0, item)
        self.clips = self.clips[:150]
        self._save_clips()

        if add_to_catalog:
            e_i, e_t, q_i, q_t = self.encode_single(im_save, item["title"])
            self.catalog_items.append(
                {
                    "id": cid,
                    "raw_id": cid,
                    "title": item["title"],
                    "alt_title": item["title"],
                    "category": "extension_clip",
                    "category_label": item["source"],
                    "image_url": item["image_url"],
                    "alt_image_url": item["image_url"],
                    "image_path": str(fpath),
                    "alt_image_path": str(fpath),
                    "source": item["source"],
                    "price": item["price"],
                    "page_url": item["page_url"],
                    "variants": clean_variants,
                }
            )
            self.cat_e_img = np.vstack([self.cat_e_img, e_i[None, :]]) if len(self.cat_e_img) else e_i[None, :]
            self.cat_e_txt = np.vstack([self.cat_e_txt, e_t[None, :]]) if len(self.cat_e_txt) else e_t[None, :]
            self.cat_q_img = np.vstack([self.cat_q_img, q_i[None, :]]) if len(self.cat_q_img) else q_i[None, :]
            self.cat_q_txt = np.vstack([self.cat_q_txt, q_t[None, :]]) if len(self.cat_q_txt) else q_t[None, :]
        return item

    def add_clips_batch(self, raw_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Parallel-fetch images and batch-encode search-result cards from Shopee/Lazada/Tiki."""
        existing_keys = {
            (c["title"].strip().lower(), c.get("page_url", "").strip()) for c in self.clips
        }
        to_fetch = []
        for it in raw_items[:35]:
            t = (it.get("title") or "").strip()
            u = (it.get("page_url") or "").strip()
            if not t or (t.lower(), u) in existing_keys:
                continue
            existing_keys.add((t.lower(), u))
            to_fetch.append(it)

        if not to_fetch:
            return {"added": 0, "catalog_size": len(self.catalog_items), "clips_count": len(self.clips)}

        def _fetch(it: Dict[str, Any]):
            im = _decode_data_url_or_fetch(it.get("image_data"), it.get("image_url"))
            if im is None:
                return None
            return it, im

        fetched = []
        with ThreadPoolExecutor(max_workers=10) as pool:
            for res in pool.map(_fetch, to_fetch):
                if res is not None:
                    fetched.append(res)

        if not fetched:
            return {"added": 0, "catalog_size": len(self.catalog_items), "clips_count": len(self.clips)}

        imgs = []
        txts = []
        new_records = []
        ts = datetime.now().strftime("%H:%M:%S · %d/%m")
        for it, im in fetched:
            cid = f"clip_{uuid.uuid4().hex[:8]}"
            fname = f"{cid}.jpg"
            fpath = CLIPPED_DIR / fname
            im_s = im.convert("RGB").copy()
            im_s.thumbnail((440, 440), Image.Resampling.LANCZOS)
            im_s.save(fpath, format="JPEG", quality=86)
            title = (it.get("title") or "").strip()
            rec = {
                "id": cid,
                "title": title,
                "price": (it.get("price") or "").strip(),
                "source": (it.get("source") or "Trình duyệt").strip(),
                "page_url": (it.get("page_url") or "").strip(),
                "image_url": f"/clipped-img/{fname}",
                "image_path": str(fpath),
                "category": "extension_clip",
                "category_label": CATEGORY_LABELS["extension_clip"],
                "timestamp": ts,
            }
            imgs.append(im_s)
            txts.append(title)
            new_records.append(rec)

        e_i = self.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
        if self.multi_txt is not None:
            raw_t = self.multi_txt.encode(txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            e_t = self._center_txt(raw_t)
        else:
            e_t = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
        q_i = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
        q_t = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)

        for rec in reversed(new_records):
            self.clips.insert(0, rec)
        self.clips = self.clips[:150]
        self._save_clips()

        for rec in new_records:
            self.catalog_items.append(
                {
                    "id": rec["id"],
                    "raw_id": rec["id"],
                    "title": rec["title"],
                    "alt_title": rec["title"],
                    "category": "extension_clip",
                    "category_label": rec["source"],
                    "image_url": rec["image_url"],
                    "alt_image_url": rec["image_url"],
                    "image_path": rec["image_path"],
                    "alt_image_path": rec["image_path"],
                    "source": rec["source"],
                    "price": rec["price"],
                    "page_url": rec["page_url"],
                }
            )
        self.cat_e_img = np.vstack([self.cat_e_img, e_i]) if len(self.cat_e_img) else e_i
        self.cat_e_txt = np.vstack([self.cat_e_txt, e_t]) if len(self.cat_e_txt) else e_t
        self.cat_q_img = np.vstack([self.cat_q_img, q_i]) if len(self.cat_q_img) else q_i
        self.cat_q_txt = np.vstack([self.cat_q_txt, q_t]) if len(self.cat_q_txt) else q_t

        return {"added": len(new_records), "catalog_size": len(self.catalog_items), "clips_count": len(self.clips)}

    @torch.inference_mode()
    def search_catalog(
        self,
        query_img: Image.Image,
        query_title: str,
        img_noise: str = "clean",
        txt_noise: str = "clean",
        top_k: int = 10,
        exclude_id: Optional[str] = None,
        query_variants: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rng = random.Random(42)
        im_q = query_img.convert("RGB")
        if img_noise != "clean":
            im_q, _ = corrupt_image(im_q, rng, mode=img_noise, severity=0.85)
        txt_q = _apply_noise_text((query_title or "").strip(), txt_noise, rng)

        e_i, e_t, q_i, q_t = self.encode_single(im_q, txt_q)
        t_enc = (time.perf_counter() - t0) * 1000.0

        # Stage 1: Fast cosine retrieval across catalog (combine clean channels smartly)
        t1 = time.perf_counter()
        sim_i = self.cat_e_img @ e_i
        sim_t = self.cat_e_txt @ e_t
        # Cross-modal rescue during Stage 1 retrieval when 1 channel is missing!
        sim_cross = 0.5 * ((self.cat_e_txt @ e_i) + (self.cat_e_img @ e_t))
        if q_i[0] > 0.5:
            stage1_score = 0.80 * sim_t + 0.20 * sim_cross
        elif q_t[0] > 0.5:
            stage1_score = 0.75 * sim_i + 0.25 * sim_cross
        else:
            stage1_score = 0.50 * sim_i + 0.40 * sim_t + 0.10 * sim_cross

        n_cat = len(self.catalog_items)
        cand_k = min(36, n_cat)
        order = np.argsort(-stage1_score)
        cand_idx: List[int] = []
        for idx in order:
            if exclude_id and self.catalog_items[int(idx)]["id"] == exclude_id:
                continue
            cand_idx.append(int(idx))
            if len(cand_idx) >= cand_k:
                break
        t_stage1 = (time.perf_counter() - t1) * 1000.0

        # Stage 2: Batched NAM-PM + Naive re-ranking
        t2 = time.perf_counter()
        B = len(cand_idx)
        e_i1 = torch.from_numpy(np.repeat(e_i[None, :], B, axis=0)).to(self.device)
        e_t1 = torch.from_numpy(np.repeat(e_t[None, :], B, axis=0)).to(self.device)
        q_i1 = torch.from_numpy(np.repeat(self._scale_q_img(q_i)[None, :], B, axis=0)).to(self.device)
        q_t1 = torch.from_numpy(np.repeat(self._scale_q_txt(q_t)[None, :], B, axis=0)).to(self.device)

        e_i2 = torch.from_numpy(self.cat_e_img[cand_idx]).to(self.device)
        e_t2 = torch.from_numpy(self.cat_e_txt[cand_idx]).to(self.device)
        q_i2 = torch.from_numpy(self._scale_q_img(self.cat_q_img[cand_idx])).to(self.device)
        q_t2 = torch.from_numpy(self._scale_q_txt(self.cat_q_txt[cand_idx])).to(self.device)

        out_nam = self.nampm_model(e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2)
        logit_nam = out_nam["logit"].cpu().numpy()
        p_nam = torch.sigmoid(out_nam["logit"]).cpu().numpy()
        g_img = out_nam["g_img"].cpu().numpy()
        g_txt = out_nam["g_txt"].cpu().numpy()
        g_cross = out_nam["g_cross"].cpu().numpy()

        out_naive = self.naive_model(e_i1, e_i2, e_t1, e_t2)
        p_naive = torch.sigmoid(out_naive["logit"]).cpu().numpy()
        t_stage2 = (time.perf_counter() - t2) * 1000.0

        # Stage 2 + Stage 3: Combine NAM-PM probability with Fine-Grained SKU Attribute Verifier
        cand_cos_i = sim_i[cand_idx]
        cand_cos_t = sim_t[cand_idx]
        qca_sim = g_img * cand_cos_i + g_txt * cand_cos_t

        calibrated_p = np.zeros(B, dtype=np.float32)
        audits: List[Dict[str, Any]] = []
        for k_i in range(B):
            c_idx = cand_idx[k_i]
            meta = self.catalog_items[c_idx]
            # Open candidate image only for top-6 high-neural candidates to verify packaging color bands fast
            cand_im = None
            if float(p_nam[k_i]) >= 0.35 and Path(meta["image_path"]).exists():
                try:
                    cand_im = Image.open(meta["image_path"]).convert("RGB")
                except Exception:
                    cand_im = None
            aud = verify_sku_consistency(
                txt_q,
                meta["title"],
                img_a=im_q if q_i[0] < 0.5 else None,
                img_b=cand_im,
                cos_txt=float(cand_cos_t[k_i]),
                variants_a=query_variants,
                variants_b=meta.get("variants") or None,
            )
            audits.append(aud)
            p_eff = float(p_nam[k_i])
            if aud.get("matched_variant") and not aud["has_conflict"]:
                # Re-score with the resolved sub-variant title so multi-option parent matches single SKU honestly!
                et_a_v = self._center_txt(
                    self.multi_txt.encode([aud["effective_title_a"]], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
                ) if self.multi_txt is not None else self.extractor.encode_texts([aud["effective_title_a"]])[0].astype(np.float32)
                et_b_v = self._center_txt(
                    self.multi_txt.encode([aud["effective_title_b"]], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
                ) if self.multi_txt is not None else self.extractor.encode_texts([aud["effective_title_b"]])[0].astype(np.float32)
                cos_t_v = float(np.dot(et_a_v, et_b_v))
                if cos_t_v >= 0.55 and float(cand_cos_i[k_i]) >= 0.52:
                    o_v = self.nampm_model(
                        e_i1[k_i:k_i+1], e_i2[k_i:k_i+1],
                        torch.from_numpy(et_a_v[None, :]).to(self.device),
                        torch.from_numpy(et_b_v[None, :]).to(self.device),
                        q_i1[k_i:k_i+1], q_i2[k_i:k_i+1], q_t1[k_i:k_i+1], q_t2[k_i:k_i+1],
                    )
                    p_v = float(torch.sigmoid(o_v["logit"]).item())
                    # Blend neural variant score with strong multimodal + exact sub-variant alignment
                    p_eff = max(p_eff, p_v, min(0.92, 0.45 * float(cand_cos_i[k_i]) + 0.55 * cos_t_v + 0.12))
            calibrated_p[k_i] = apply_sku_calibration(p_eff, aud)

        rank_score = calibrated_p + 0.12 * qca_sim
        rank_order = np.argsort(-rank_score)[:top_k]
        results = []
        for r_i in rank_order:
            ri = int(r_i)
            c_idx = cand_idx[ri]
            meta = self.catalog_items[c_idx]
            prob_neural = float(p_nam[ri])
            prob_n = float(calibrated_p[ri])
            prob_v = float(p_naive[ri])
            aud = audits[ri]
            results.append(
                {
                    "id": meta["id"],
                    "title": meta["title"],
                    "category": meta["category"],
                    "category_label": meta["category_label"],
                    "source": meta.get("source", "Lazada VN"),
                    "price": meta.get("price", ""),
                    "page_url": meta.get("page_url", ""),
                    "image_url": meta["image_url"],
                    "nampm_prob": round(prob_n, 4),
                    "nampm_neural_prob": round(prob_neural, 4),
                    "naive_prob": round(prob_v, 4),
                    "is_match": bool(prob_n >= self.nampm_th),
                    "g_img": round(float(g_img[ri]), 4),
                    "g_txt": round(float(g_txt[ri]), 4),
                    "g_cross": round(float(g_cross[ri]), 4),
                    "cos_img": round(float(sim_i[c_idx]), 4),
                    "cos_txt": round(float(sim_t[c_idx]), 4),
                    "sku_audit": {
                        "has_conflict": aud["has_conflict"],
                        "conflicts": aud["conflicts"],
                        "matches": aud["matches"],
                        "matched_variant": aud.get("matched_variant"),
                    },
                }
            )

        return {
            "query": {
                "processed_title": txt_q if txt_q else "(Tiêu đề trống)",
                "processed_image": _img_to_data_url(im_q, max_side=360),
                "img_noise": img_noise,
                "txt_noise": txt_noise,
                "cues": _format_cues(q_i, q_t),
            },
            "telemetry": {
                "catalog_size": n_cat,
                "stage1_candidates": B,
                "encode_ms": round(t_enc, 1),
                "stage1_ms": round(t_stage1, 2),
                "stage2_ms": round(t_stage2, 2),
                "nampm_threshold": round(self.nampm_th, 3),
                "naive_threshold": round(self.naive_th, 3),
                "device": self.device,
                "multilingual": self.multilingual_active,
            },
            "results": results,
        }

    @torch.inference_mode()
    def compare_pair(
        self,
        img_a: Image.Image,
        title_a: str,
        img_b: Image.Image,
        title_b: str,
        img_b_noise: str = "clean",
        txt_b_noise: str = "clean",
        variants_a: Optional[List[str]] = None,
        variants_b: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        rng = random.Random(42)
        im_a = img_a.convert("RGB")
        im_b = img_b.convert("RGB")
        if img_b_noise != "clean":
            im_b, _ = corrupt_image(im_b, rng, mode=img_b_noise, severity=0.85)
        t_a = (title_a or "").strip()
        t_b = _apply_noise_text((title_b or "").strip(), txt_b_noise, rng)

        e_i1, e_t1, q_i1, q_t1 = self.encode_single(im_a, t_a)
        e_i2, e_t2, q_i2, q_t2 = self.encode_single(im_b, t_b)

        t1 = time.perf_counter()
        ti1 = torch.from_numpy(e_i1[None, :]).to(self.device)
        ti2 = torch.from_numpy(e_i2[None, :]).to(self.device)
        tt1 = torch.from_numpy(e_t1[None, :]).to(self.device)
        tt2 = torch.from_numpy(e_t2[None, :]).to(self.device)
        tqi1 = torch.from_numpy(self._scale_q_img(q_i1)[None, :]).to(self.device)
        tqi2 = torch.from_numpy(self._scale_q_img(q_i2)[None, :]).to(self.device)
        tqt1 = torch.from_numpy(self._scale_q_txt(q_t1)[None, :]).to(self.device)
        tqt2 = torch.from_numpy(self._scale_q_txt(q_t2)[None, :]).to(self.device)

        out_nam = self.nampm_model(ti1, ti2, tt1, tt2, tqi1, tqi2, tqt1, tqt2)
        p_nam = float(torch.sigmoid(out_nam["logit"]).item())
        p_img_aux = float(torch.sigmoid(out_nam["logit_img"]).item())
        p_txt_aux = float(torch.sigmoid(out_nam["logit_txt"]).item())
        g_img = float(out_nam["g_img"].item())
        g_txt = float(out_nam["g_txt"].item())
        g_cross = float(out_nam["g_cross"].item())

        out_naive = self.naive_model(ti1, ti2, tt1, tt2)
        p_naive = float(torch.sigmoid(out_naive["logit"]).item())

        cos_img = float(np.dot(e_i1, e_i2))
        cos_txt = float(np.dot(e_t1, e_t2))
        sku_audit = verify_sku_consistency(
            t_a,
            t_b,
            img_a=im_a if q_i1[0] < 0.5 else None,
            img_b=im_b if q_i2[0] < 0.5 else None,
            cos_txt=cos_txt,
            variants_a=variants_a,
            variants_b=variants_b,
        )

        # If a multi-option parent listing matched one of its selectable sub-variants against a single-SKU listing,
        # re-evaluate NAM-PM with that resolved variant title!
        p_effective = p_nam
        if sku_audit.get("matched_variant") and not sku_audit["has_conflict"]:
            _, e_t1_v, _, _ = self.encode_single(im_a, sku_audit["effective_title_a"])
            _, e_t2_v, _, _ = self.encode_single(im_b, sku_audit["effective_title_b"])
            cos_txt_v = float(np.dot(e_t1_v, e_t2_v))
            cos_txt = max(cos_txt, cos_txt_v)
            if cos_txt_v >= 0.52 and cos_img >= 0.52:
                out_v = self.nampm_model(
                    ti1, ti2,
                    torch.from_numpy(e_t1_v[None, :]).to(self.device),
                    torch.from_numpy(e_t2_v[None, :]).to(self.device),
                    tqi1, tqi2, tqt1, tqt2,
                )
                p_v = float(torch.sigmoid(out_v["logit"]).item())
                p_effective = max(p_nam, p_v, min(0.92, 0.45 * cos_img + 0.55 * cos_txt_v + 0.12))

        p_nam_final = apply_sku_calibration(p_effective, sku_audit)

        infer_ms = (time.perf_counter() - t1) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "nampm": {
                "prob": round(p_nam_final, 4),
                "neural_prob": round(p_nam, 4),
                "threshold": round(self.nampm_th, 3),
                "is_match": bool(p_nam_final >= self.nampm_th),
                "g_img": round(g_img, 4),
                "g_txt": round(g_txt, 4),
                "g_cross": round(g_cross, 4),
                "branch_img_prob": round(p_img_aux, 4),
                "branch_txt_prob": round(p_txt_aux, 4),
            },
            "sku_audit": {
                "has_conflict": sku_audit["has_conflict"],
                "penalty": sku_audit["penalty"],
                "conflicts": sku_audit["conflicts"],
                "matches": sku_audit["matches"],
                "matched_variant": sku_audit.get("matched_variant"),
                "color_note": sku_audit["color_note"],
            },
            "naive": {
                "prob": round(p_naive, 4),
                "threshold": round(self.naive_th, 3),
                "is_match": bool(p_naive >= self.naive_th),
            },
            "similarities": {
                "cos_img": round(cos_img, 4),
                "cos_txt": round(cos_txt, 4),
                "cross_a_to_b": round(float(np.dot(e_t1, e_i2)), 4),
                "cross_b_to_a": round(float(np.dot(e_i1, e_t2)), 4),
            },
            "processed_a": {
                "title": t_a if t_a else "(Tiêu đề trống)",
                "image": _img_to_data_url(im_a, max_side=420),
            },
            "processed_b": {
                "title": t_b if t_b else "(Tiêu đề trống)",
                "image": _img_to_data_url(im_b, max_side=420),
            },
            "cues_a": _format_cues(q_i1, q_t1),
            "cues_b": _format_cues(q_i2, q_t2),
            "latency_ms": {"infer": round(infer_ms, 2), "total": round(total_ms, 1)},
        }

    @torch.inference_mode()
    def scan_live_page(
        self,
        target: Dict[str, Any],
        raw_items: List[Dict[str, Any]],
        also_save_to_catalog: bool = True,
    ) -> Dict[str, Any]:
        """Directly score ALL visible product cards on a live Shopee/Lazada/Tiki search page against `target`."""
        t0 = time.perf_counter()
        target_img = Image.open(target["image_path"]).convert("RGB")
        target_title = target["title"]
        target_variants = target.get("variants") or []
        e_i1, e_t1, q_i1, q_t1 = self.encode_single(target_img, target_title)

        # Fetch all visible card thumbnails in parallel
        def _fetch(it: Dict[str, Any]):
            t = (it.get("title") or "").strip()
            if not t:
                return None
            im = _decode_data_url_or_fetch(it.get("image_data"), it.get("image_url"))
            if im is None:
                im = make_missing_image((224, 224))
            return it, im

        fetched = []
        seen_keys = set()
        for it in raw_items[:45]:
            k = ((it.get("title") or "").strip().lower()[:45], (it.get("page_url") or "").strip())
            if k in seen_keys:
                continue
            seen_keys.add(k)
            fetched.append(it)

        loaded = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            for r in pool.map(_fetch, fetched):
                if r is not None:
                    loaded.append(r)

        if not loaded:
            return {"target": target, "total_scanned": 0, "matched_count": 0, "results": [], "elapsed_ms": 0}

        imgs = [im for _, im in loaded]
        txts = [(it.get("title") or "").strip() for it, _ in loaded]
        e_i2_np = self.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
        if self.multi_txt is not None:
            raw_t = self.multi_txt.encode(txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            e_t2_np = self._center_txt(raw_t)
        else:
            e_t2_np = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
        q_i2_np = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
        q_t2_np = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)

        B = len(loaded)
        ti1 = torch.from_numpy(np.repeat(e_i1[None, :], B, axis=0)).to(self.device)
        tt1 = torch.from_numpy(np.repeat(e_t1[None, :], B, axis=0)).to(self.device)
        tqi1 = torch.from_numpy(np.repeat(self._scale_q_img(q_i1)[None, :], B, axis=0)).to(self.device)
        tqt1 = torch.from_numpy(np.repeat(self._scale_q_txt(q_t1)[None, :], B, axis=0)).to(self.device)

        ti2 = torch.from_numpy(e_i2_np).to(self.device)
        tt2 = torch.from_numpy(e_t2_np).to(self.device)
        tqi2 = torch.from_numpy(self._scale_q_img(q_i2_np)).to(self.device)
        tqt2 = torch.from_numpy(self._scale_q_txt(q_t2_np)).to(self.device)

        out_nam = self.nampm_model(ti1, ti2, tt1, tt2, tqi1, tqi2, tqt1, tqt2)
        p_nam = torch.sigmoid(out_nam["logit"]).cpu().numpy()
        g_img = out_nam["g_img"].cpu().numpy()
        g_txt = out_nam["g_txt"].cpu().numpy()
        g_cross = out_nam["g_cross"].cpu().numpy()
        out_naive = self.naive_model(ti1, ti2, tt1, tt2)
        p_naive = torch.sigmoid(out_naive["logit"]).cpu().numpy()

        sim_i = e_i2_np @ e_i1
        sim_t = e_t2_np @ e_t1

        scored = []
        for idx, (it, im) in enumerate(loaded):
            title = txts[idx]
            aud = verify_sku_consistency(
                target_title,
                title,
                img_a=target_img,
                img_b=im if q_i2_np[idx, 0] < 0.5 else None,
                cos_txt=float(sim_t[idx]),
                variants_a=target_variants,
                variants_b=it.get("variants") or None,
            )
            p_eff = float(p_nam[idx])
            if aud.get("matched_variant") and not aud["has_conflict"] and float(sim_i[idx]) >= 0.50:
                p_eff = max(p_eff, min(0.92, 0.45 * float(sim_i[idx]) + 0.55 * max(0.55, float(sim_t[idx])) + 0.12))
            p_cal = apply_sku_calibration(p_eff, aud)
            scored.append(
                {
                    "id": f"live_{idx}",
                    "title": title,
                    "price": (it.get("price") or "").strip(),
                    "source": (it.get("source") or "Sàn TMĐT").strip(),
                    "category_label": f"Quét trực tiếp · {(it.get('source') or 'Sàn').strip()}",
                    "page_url": (it.get("page_url") or "").strip(),
                    "image_url": _img_to_data_url(im, max_side=240),
                    "nampm_prob": round(p_cal, 4),
                    "nampm_neural_prob": round(float(p_nam[idx]), 4),
                    "naive_prob": round(float(p_naive[idx]), 4),
                    "is_match": bool(p_cal >= self.nampm_th),
                    "g_img": round(float(g_img[idx]), 4),
                    "g_txt": round(float(g_txt[idx]), 4),
                    "g_cross": round(float(g_cross[idx]), 4),
                    "cos_img": round(float(sim_i[idx]), 4),
                    "cos_txt": round(float(sim_t[idx]), 4),
                    "sku_audit": {
                        "has_conflict": aud["has_conflict"],
                        "conflicts": aud["conflicts"],
                        "matches": aud["matches"],
                        "matched_variant": aud.get("matched_variant"),
                    },
                }
            )

        scored.sort(key=lambda r: -(r["nampm_prob"] + 0.12 * (r["g_img"] * r["cos_img"] + r["g_txt"] * r["cos_txt"])))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if also_save_to_catalog:
            # Also persist newly discovered search-page items into the local catalog in background
            self.add_clips_batch(raw_items[:25])

        result = {
            "target": {
                "id": target["id"],
                "title": target_title,
                "price": target.get("price", ""),
                "source": target.get("source", ""),
                "image_url": target["image_url"],
                "variants": target_variants,
            },
            "total_scanned": len(scored),
            "matched_count": sum(1 for r in scored if r["is_match"]),
            "threshold": round(self.nampm_th, 3),
            "naive_threshold": round(self.naive_th, 3),
            "elapsed_ms": elapsed_ms,
            "results": scored,
        }
        self.last_scan = result
        return result


# ==============================================================================
# FASTAPI APP & ROUTES
# ==============================================================================

ENGINE: Optional[WorkbenchEngine] = None


def get_engine() -> WorkbenchEngine:
    global ENGINE
    if ENGINE is None:
        ENGINE = WorkbenchEngine()
    return ENGINE


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    get_engine()
    yield


app = FastAPI(title="NAM-PM Workbench", version="2.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if VN_IMG_DIR.exists():
    app.mount("/catalog-img", StaticFiles(directory=str(VN_IMG_DIR)), name="catalog-img")
app.mount("/clipped-img", StaticFiles(directory=str(CLIPPED_DIR)), name="clipped-img")
if WEB_UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_UI_DIR)), name="static")


@app.get("/")
def serve_home():
    index = WEB_UI_DIR / "index.html"
    if not index.exists():
        return JSONResponse({"error": "web_ui/index.html not found"}, status_code=404)
    return FileResponse(str(index))


@app.get("/api/health")
def api_health():
    eng = get_engine()
    return {
        "status": "ready",
        "device": eng.device,
        "multilingual": eng.multilingual_active,
        "catalog_size": len(eng.catalog_items),
        "clips_count": len(eng.clips),
        "nampm_threshold": round(eng.nampm_th, 3),
        "naive_threshold": round(eng.naive_th, 3),
        "active_pair": eng.active_pair,
        "extension_dir": str(ROOT_DIR / "chrome_extension"),
    }


@app.get("/api/catalog")
def api_catalog(category: str = "all", q: str = "", limit: int = 36):
    eng = get_engine()
    items = eng.catalog_items
    if category and category != "all":
        items = [it for it in items if it["category"] == category]
    if q.strip():
        ql = q.strip().lower()
        items = [it for it in items if ql in it["title"].lower() or ql in it["category_label"].lower()]

    # Category counts
    counts: Dict[str, int] = {"all": len(eng.catalog_items)}
    for it in eng.catalog_items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1

    out = [
        {
            "id": it["id"],
            "title": it["title"],
            "alt_title": it["alt_title"],
            "category": it["category"],
            "category_label": it["category_label"],
            "image_url": it["image_url"],
            "alt_image_url": it["alt_image_url"],
            "source": it.get("source", "Lazada VN"),
            "price": it.get("price", ""),
        }
        for it in items[:limit]
    ]
    return {"total": len(items), "counts": counts, "categories": CATEGORY_LABELS, "items": out}


@app.post("/api/search")
async def api_search(
    title: str = Form(""),
    img_noise: str = Form("clean"),
    txt_noise: str = Form("clean"),
    top_k: int = Form(8),
    sample_id: str = Form(""),
    clip_id: str = Form(""),
    image_url: str = Form(""),
    image_data: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    eng = get_engine()
    img: Optional[Image.Image] = None
    query_title = (title or "").strip()
    exclude_id: Optional[str] = None

    if file is not None and file.filename:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        query_variants: Optional[List[str]] = None
    elif clip_id:
        match = next((c for c in eng.clips if c["id"] == clip_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy sản phẩm đã lưu")
        img = Image.open(match["image_path"]).convert("RGB")
        if not query_title:
            query_title = match["title"]
        exclude_id = clip_id
        query_variants = match.get("variants") or None
    elif sample_id:
        # Use alt_image (second distinct view!) + alt_title to test honest cross-view retrieval!
        match = next((it for it in eng.catalog_items if it["id"] == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy sản phẩm mẫu")
        img = Image.open(match["alt_image_path"]).convert("RGB")
        if not query_title:
            query_title = match["alt_title"]
        query_variants = match.get("variants") or None
    elif image_data or image_url:
        img = _decode_data_url_or_fetch(image_data, image_url)
        query_variants = None
    else:
        query_variants = None

    if img is None:
        if query_title:
            # Allow text-only query seamlessly by treating image as missing!
            img = make_missing_image((224, 224))
        else:
            raise HTTPException(status_code=400, detail="Cần cung cấp ít nhất một ảnh hoặc tiêu đề sản phẩm")

    return eng.search_catalog(
        query_img=img,
        query_title=query_title,
        img_noise=img_noise,
        txt_noise=txt_noise,
        top_k=max(1, min(20, top_k)),
        exclude_id=exclude_id,
        query_variants=query_variants,
    )


def _parse_variants_field(raw: str) -> Optional[List[str]]:
    s = (raw or "").strip()
    if not s:
        return None
    if s.startswith("["):
        try:
            arr = json.loads(s)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
        except Exception:
            pass
    parts = [p.strip() for p in s.replace("|", ",").split(",") if p.strip()]
    return parts or None


@app.post("/api/compare")
async def api_compare(
    title_a: str = Form(""),
    title_b: str = Form(""),
    img_b_noise: str = Form("clean"),
    txt_b_noise: str = Form("clean"),
    sample_id_a: str = Form(""),
    sample_id_b: str = Form(""),
    clip_id_a: str = Form(""),
    clip_id_b: str = Form(""),
    variants_a: str = Form(""),
    variants_b: str = Form(""),
    file_a: Optional[UploadFile] = File(None),
    file_b: Optional[UploadFile] = File(None),
):
    eng = get_engine()

    async def resolve_side(file_obj, sample_id, clip_id, title_val, var_str, use_alt: bool):
        im = None
        tx = (title_val or "").strip()
        vs = _parse_variants_field(var_str)
        if file_obj is not None and file_obj.filename:
            im = Image.open(io.BytesIO(await file_obj.read())).convert("RGB")
        elif clip_id:
            m = next((c for c in eng.clips if c["id"] == clip_id), None)
            if m:
                im = Image.open(m["image_path"]).convert("RGB")
                tx = tx or m["title"]
                vs = vs or (m.get("variants") or None)
        elif sample_id:
            m = next((it for it in eng.catalog_items if it["id"] == sample_id), None)
            if m:
                path_key = "alt_image_path" if use_alt else "image_path"
                title_key = "alt_title" if use_alt else "title"
                im = Image.open(m[path_key]).convert("RGB")
                tx = tx or m[title_key]
                vs = vs or (m.get("variants") or None)
        return im, tx, vs

    same_sample = bool(sample_id_a and sample_id_b and sample_id_a == sample_id_b)
    im_a, tx_a, va_list = await resolve_side(file_a, sample_id_a, clip_id_a, title_a, variants_a, use_alt=False)
    im_b, tx_b, vb_list = await resolve_side(file_b, sample_id_b, clip_id_b, title_b, variants_b, use_alt=same_sample)

    if im_a is None and tx_a:
        im_a = make_missing_image((224, 224))
    if im_b is None and tx_b:
        im_b = make_missing_image((224, 224))
    if im_a is None or im_b is None:
        raise HTTPException(status_code=400, detail="Cần chọn hoặc tải ảnh cho cả sản phẩm A và sản phẩm B")

    return eng.compare_pair(
        im_a, tx_a, im_b, tx_b,
        img_b_noise=img_b_noise,
        txt_b_noise=txt_b_noise,
        variants_a=va_list,
        variants_b=vb_list,
    )


class ClipIngestPayload(BaseModel):
    title: str
    image_url: Optional[str] = None
    image_data: Optional[str] = None
    price: Optional[str] = ""
    source: Optional[str] = "Shopee / Lazada"
    page_url: Optional[str] = ""
    variants: Optional[List[str]] = None
    slot: Optional[str] = "search"  # "search" | "target" | "A" | "B" | "catalog"
    add_to_catalog: bool = True


@app.post("/api/clips")
def api_ingest_clip(payload: ClipIngestPayload):
    """Ingest a live product directly from the Chrome/Edge Extension on Shopee/Lazada/Tiki."""
    eng = get_engine()
    img = _decode_data_url_or_fetch(payload.image_data, payload.image_url)
    if img is None:
        img = make_missing_image((224, 224))
    clip = eng.add_clip(
        title=payload.title,
        img=img,
        price=payload.price or "",
        source=payload.source or "Trình duyệt",
        page_url=payload.page_url or "",
        variants=payload.variants,
        add_to_catalog=payload.add_to_catalog,
    )
    if payload.slot in ("search", "target"):
        eng.active_target = clip
    if payload.slot in ("A", "B"):
        eng.active_pair[payload.slot] = clip["id"]

    resp: Dict[str, Any] = {
        "clip": clip,
        "active_pair": eng.active_pair,
        "active_target": eng.active_target,
        "workbench_url": f"http://127.0.0.1:8000/?clip={clip['id']}&slot={payload.slot}",
    }
    if payload.slot == "search":
        search_res = eng.search_catalog(
            query_img=img,
            query_title=clip["title"],
            top_k=5,
            exclude_id=clip["id"],
            query_variants=clip.get("variants") or None,
        )
        resp["quick_matches"] = search_res["results"][:3]
        resp["telemetry"] = search_res["telemetry"]
    return resp


class ScanPagePayload(BaseModel):
    target_id: Optional[str] = None
    items: List[Dict[str, Any]]
    save_to_catalog: bool = True


@app.get("/api/target")
def api_get_target():
    eng = get_engine()
    return {"target": eng.active_target}


@app.post("/api/scan-page")
def api_scan_live_page(payload: ScanPagePayload):
    """Compare ALL live product cards on the user's open Shopee/Lazada/Tiki search tab against active_target."""
    eng = get_engine()
    target = eng.active_target
    if payload.target_id:
        found = next((c for c in eng.clips if c["id"] == payload.target_id), None)
        if found:
            target = found
            eng.active_target = found
    if target is None:
        raise HTTPException(status_code=400, detail="Chưa có sản phẩm mẫu đang tìm. Hãy mở 1 trang sản phẩm và bấm Tìm tương tự trước.")
    res = eng.scan_live_page(target, payload.items, also_save_to_catalog=payload.save_to_catalog)
    res["workbench_url"] = "http://127.0.0.1:8000/?mode=live_scan"
    return res


@app.get("/api/scan-page/latest")
def api_get_latest_scan():
    eng = get_engine()
    return {"scan": eng.last_scan}


@app.post("/api/cluster/benchmark")
def api_cluster_benchmark(
    num_products: int = Form(12),
    noisy_mode: bool = Form(True),
    seed: int = Form(42),
    threshold: Optional[float] = Form(None),
):
    """Run 3-stage multimodal graph clustering on a realistic messy multi-marketplace dump."""
    eng = get_engine()
    records = build_realistic_benchmark_batch(
        eng,
        num_products=max(4, min(25, num_products)),
        noisy_mode=noisy_mode,
        seed=seed,
    )
    res = run_multimodal_clustering(eng, records, threshold_override=threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    return res


@app.post("/api/cluster/clips")
def api_cluster_clips(threshold: Optional[float] = Form(None)):
    """Cluster all products captured from Shopee/Lazada/Tiki via the Chrome/Edge Extension."""
    eng = get_engine()
    if not eng.clips:
        raise HTTPException(status_code=400, detail="Hộp thư tiện ích chưa có sản phẩm nào để gom cụm.")
    records = []
    for c in eng.clips[:100]:
        try:
            im = Image.open(c["image_path"]).convert("RGB")
        except Exception:
            im = make_missing_image((224, 224))
        p_raw = c.get("price", "")
        records.append(
            {
                "id": c["id"],
                "gt_cluster": None,
                "title": c["title"],
                "pil_img": im,
                "image_url": c["image_url"],
                "price_num": parse_price_vnd(p_raw),
                "price_raw": p_raw,
                "source": c.get("source", "Trình duyệt"),
                "page_url": c.get("page_url", ""),
                "variants": c.get("variants") or [],
                "noise_tag": "Sạch",
            }
        )
    res = run_multimodal_clustering(eng, records, threshold_override=threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    return res


@app.post("/api/cluster/upload")
async def api_cluster_upload(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
):
    """Upload a .csv or .xlsx product table from 2+ marketplaces and run batch NAM-PM clustering."""
    eng = get_engine()
    raw = await file.read()
    try:
        records = parse_uploaded_table(raw, file.filename or "upload.csv", eng, max_rows=120)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if len(records) < 2:
        raise HTTPException(status_code=400, detail="Cần ít nhất 2 dòng sản phẩm hợp lệ trong file để gom cụm.")
    res = run_multimodal_clustering(eng, records, threshold_override=threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    return res


@app.get("/api/cluster/sample-csv")
def api_cluster_sample_csv():
    """Download a realistic Vietnamese CSV template (Shopee + Lazada + Tiki) ready for Excel & upload."""
    eng = get_engine()
    data = build_sample_csv_bytes(eng)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mau_gom_cum_nhieu_san_nhom14.csv"'},
    )


@app.get("/api/cluster/export-csv")
def api_cluster_export_csv():
    """Export the most recent clustering & price-comparison result as Excel-ready UTF-8-BOM CSV."""
    eng = get_engine()
    if not eng.last_cluster_export:
        raise HTTPException(status_code=404, detail="Chưa có kết quả gom cụm nào để xuất file CSV.")
    data = export_clusters_csv_bytes(eng.last_cluster_export)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="ket_qua_gom_cum_NAM_PM.csv"'},
    )


class BatchClipPayload(BaseModel):
    items: List[Dict[str, Any]]


@app.post("/api/clips/batch")
def api_ingest_clips_batch(payload: BatchClipPayload):
    """Batch-ingest a full Shopee/Lazada/Tiki search results page into the local catalog."""
    eng = get_engine()
    return eng.add_clips_batch(payload.items)


@app.get("/api/clips")
def api_list_clips():
    eng = get_engine()
    return {"clips": eng.clips, "active_pair": eng.active_pair}


@app.delete("/api/clips/{clip_id}")
def api_delete_clip(clip_id: str):
    eng = get_engine()
    before = len(eng.clips)
    eng.clips = [c for c in eng.clips if c["id"] != clip_id]
    if len(eng.clips) == before:
        raise HTTPException(status_code=404, detail="Không tìm thấy mục cần xóa")
    eng._save_clips()
    for s in ("A", "B"):
        if eng.active_pair.get(s) == clip_id:
            eng.active_pair[s] = None
    return {"deleted": clip_id, "remaining": len(eng.clips)}


def main() -> None:
    import uvicorn
    uvicorn.run("src.web_app:app", host="127.0.0.1", port=8000, reload=False, log_level="info")


if __name__ == "__main__":
    main()
