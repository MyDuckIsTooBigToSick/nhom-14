"""Production FastAPI Workbench Backend for NAM-PM v2 (Noise-Adaptive + Cross-Encoder + OCR + Continual Learning).

Integrates all 5 specialized upgrades:
  - Part 1: Fixed realistic VN noise augmentations & domain-native quality cue scaling (`cue_scalers_vn.npz`)
  - Part 2: Packaging OCR (`RapidOCR`) + Multilingual Cross-Encoder (`mmarco-mMiniLMv2-L12-H384-v1`)
  - Part 3: Domain-Agnostic Structured SKU Attribute & Conflict Reasoner (v2)
  - Part 4: Anti-Overfitting `NAMPMv2` (residual metric adapters + QCA-Gate + Temperature Scaling + Uncertainty/OOD)
  - Part 5: Unlimited SQLite Live Data Lake + Active Learning Queue + Autonomous Teacher Harvesting + Continual Update
"""

from __future__ import annotations

import base64
import copy
import csv
import io
import ipaddress
import json
import os
import random
import socket
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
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
from src.cloud_sync import CloudStateSync
from src.continual_learning import (
    LiveDataLake,
    apply_precedent_memory,
    compute_effective_ood,
    compute_ood_score,
    pack_pair_feature_dict,
)
from src.cross_reranker import MultilingualCrossReranker, canonicalize_vn_title
from src.feature_extractor import CLIPFeatureExtractor
from src.models import NAMPM, NAMPMv2, NaiveMultimodalMatcher
from src.noise_engine import (
    VN_SPAM_KEYWORDS,
    apply_domain_cue_scaler,
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    make_missing_image,
)
from src.packaging_ocr import PackagingOCR, should_run_ocr

WEB_UI_DIR = ROOT_DIR / "web_ui"
VN_DIR = DATA_DIR / "vn_lazada"
VN_IMG_DIR = VN_DIR / "images"
CLIPPED_DIR = DATA_DIR / "clipped_items"
CLIPPED_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_JSON = CLIPPED_DIR / "clips.json"
CATALOG_CACHE_V2 = VN_DIR / "workbench_catalog_v2_index.npz"
CATALOG_CACHE_V1 = VN_DIR / "workbench_catalog_large_index.npz"
LARGE_PARQUET = VN_DIR / "vn_lazada_large.parquet"
MULTILINGUAL_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
V2_BASE_CKPT = CHECKPOINT_DIR / "M8_NAM_PM_v2.pt"
V2_LIVE_CKPT = CHECKPOINT_DIR / "M8_NAM_PM_v2_live.pt"
REPLAY_BUFFER_PATH = CHECKPOINT_DIR / "t0_replay_buffer.npz"

CATEGORY_LABELS = {
    "home_lifestyle": "Nhà cửa & Đời sống",
    "health_beauty": "Sức khỏe & Sắc đẹp",
    "electronic": "Điện tử & Phụ kiện",
    "fashion": "Thời trang",
    "babies_toys": "Mẹ & Bé",
    "extension_clip": "Lưu từ trình duyệt",
    "live_ingested": "Dữ liệu thu thập mới",
}


def _img_to_data_url(img: Image.Image, max_side: int = 440) -> str:
    im = img.convert("RGB").copy()
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# Security guardrails: decompression-bomb cap, bounded downloads/uploads, SSRF protection & URL sanitization
Image.MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_FETCH_BYTES = 8 * 1024 * 1024     # 8 MB max remote image fetch
MAX_IMAGE_UPLOAD_BYTES = 12 * 1024 * 1024   # 12 MB max uploaded image
MAX_TABLE_UPLOAD_BYTES = 15 * 1024 * 1024   # 15 MB max CSV/XLSX upload
MAX_BUNDLE_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB max ZIP/DB import (zip-bomb protected)


def _sanitize_http_url(raw: Optional[str]) -> str:
    """Permit ONLY http:// and https:// URLs (blocks javascript:, data:, vbscript:, file:// XSS/SSRF)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        parsed = urllib.parse.urlparse(s)
        if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
            return s
    except Exception:
        pass
    return ""


def _is_safe_public_url(url: str) -> bool:
    """SSRF defense: ensure URL uses http(s) and ALL resolved DNS IPs are strictly global/public."""
    s = _sanitize_http_url(url)
    if not s:
        return False
    try:
        parsed = urllib.parse.urlparse(s)
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
            return False
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        if port not in (80, 443, 8080, 8443):
            return False
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            ip_str = info[4][0]
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block SSRF bypass via HTTP 301/302 redirects to internal/private IP addresses."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        abs_url = urllib.parse.urljoin(req.full_url, newurl)
        if not _is_safe_public_url(abs_url):
            raise urllib.error.URLError("Blocked unsafe redirect target")
        return super().redirect_request(req, fp, code, msg, headers, abs_url)


_SAFE_URL_OPENER = urllib.request.build_opener(_SafeRedirectHandler)


async def _read_upload_limited(upload: UploadFile, max_bytes: int, label: str = "Tệp tải lên") -> bytes:
    """Read an UploadFile in bounded chunks to prevent memory-exhaustion DoS."""
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(256 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} vượt quá giới hạn an toàn ({max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _safe_zip_read(zf: zipfile.ZipFile, member_name: str, max_bytes: int = MAX_BUNDLE_UPLOAD_BYTES) -> bytes:
    """Safely extract a single ZIP member with zip-bomb uncompressed-size guards."""
    info = zf.getinfo(member_name)
    if info.file_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Nội dung nén '{member_name}' vượt quá giới hạn an toàn ({max_bytes // (1024 * 1024)} MB).",
        )
    with zf.open(info, "r") as fp:
        data = fp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail="Phát hiện file nén vượt ngưỡng an toàn (nghi vấn zip-bomb).")
    return data


def _decode_data_url_or_fetch(image_data: Optional[str], image_url: Optional[str]) -> Optional[Image.Image]:
    if image_data:
        try:
            if len(image_data) > MAX_IMAGE_UPLOAD_BYTES * 2:
                return None
            raw = image_data.split(",", 1)[1] if "," in image_data else image_data
            decoded = base64.b64decode(raw, validate=False)
            if len(decoded) > MAX_IMAGE_UPLOAD_BYTES:
                return None
            return Image.open(io.BytesIO(decoded)).convert("RGB")
        except Exception:
            pass
    if image_url and _is_safe_public_url(image_url):
        try:
            ref = "https://shopee.vn/" if ("susercontent" in image_url or "shopee" in image_url) else (
                "https://www.lazada.vn/" if ("slatic" in image_url or "lazada" in image_url) else ""
            )
            hdrs = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            }
            if ref:
                hdrs["Referer"] = ref
            req = urllib.request.Request(image_url, headers=hdrs)
            with _SAFE_URL_OPENER.open(req, timeout=5) as resp:
                raw_bytes = resp.read(MAX_IMAGE_FETCH_BYTES + 1)
                if len(raw_bytes) > MAX_IMAGE_FETCH_BYTES:
                    return None
                return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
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


def _pack_cf(ce: Dict[str, float]) -> np.ndarray:
    return np.array(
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


class WorkbenchEngine:
    """Assembled NAM-PM v2 Engine: CLIP + mCLIP + Multilingual Cross-Encoder + RapidOCR + Live Data Lake."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME, device=self.device)
        try:
            self.multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=self.device, local_files_only=True)
            self.multilingual_active = True
        except Exception:
            try:
                self.multi_txt = SentenceTransformer(MULTILINGUAL_TEXT_MODEL, device=self.device)
                self.multilingual_active = True
            except Exception:
                self.multi_txt = None
                self.multilingual_active = False

        # Part 2: Multilingual Cross-Encoder + Packaging OCR
        self.reranker = MultilingualCrossReranker(device=self.device)
        self.ocr = PackagingOCR()

        # Part 5: Unlimited SQLite Live Data Lake & Continual Learning Manager
        # Cloud 24/7 State Persistence restores & losslessly merges remote lake.db BEFORE LiveDataLake init
        self.cloud_sync = CloudStateSync(
            lake_db_path=DATA_DIR / "live_lake" / "lake.db",
            live_ckpt_path=V2_LIVE_CKPT,
            versions_dir=CHECKPOINT_DIR / "versions",
            clips_json_path=CLIPS_JSON,
        )
        self.cloud_sync.restore_on_startup()

        self.lake = LiveDataLake()
        self.cloud_sync.on_remote_merged = self.lake._invalidate_memory_caches

        # Load Naive Baseline (v1) for side-by-side comparison
        naive_vn = CHECKPOINT_DIR / "M4_Naive_VN.pt"
        self.naive_mu_txt: Optional[np.ndarray] = None
        if self.multilingual_active and naive_vn.exists():
            naive_ckpt = torch.load(naive_vn, map_location=self.device, weights_only=False)
            self.naive_mu_txt = np.asarray(naive_ckpt["mu_txt"], dtype=np.float32)
            self.naive_th = max(0.50, float(naive_ckpt["threshold"]))
        else:
            naive_ckpt = torch.load(CHECKPOINT_DIR / "M4_Naive_Fusion.pt", map_location=self.device, weights_only=False)
            self.naive_th = float(naive_ckpt["threshold"])
        self.naive_model = NaiveMultimodalMatcher(EMBED_DIM, 384).to(self.device)
        self.naive_model.load_state_dict(naive_ckpt["state_dict"])
        self.naive_model.eval()

        # Part 4: Load NAM-PM v2 (preferring live continual version if promoted, else base M8_NAM_PM_v2.pt)
        self.use_v2 = False
        self.mu_txt: Optional[np.ndarray] = None
        self.proto_img: Optional[np.ndarray] = None
        self.proto_txt: Optional[np.ndarray] = None
        self.model_version = "v2_base"
        self.temperature = 1.0

        v2_path = V2_LIVE_CKPT if V2_LIVE_CKPT.exists() else V2_BASE_CKPT
        if v2_path.exists():
            ck = torch.load(v2_path, map_location=self.device, weights_only=False)
            sc = ck.get("scalers")
            if sc is None:
                sc_npz = np.load(CHECKPOINT_DIR / "cue_scalers_vn.npz")
                sc = {k: sc_npz[k].astype(np.float32) for k in sc_npz.files}
            self.scalers = {k: np.asarray(v, dtype=np.float32) for k, v in sc.items()}
            self.img_mean = self.scalers["img_mean"]
            self.img_scale = self.scalers["img_scale"]
            self.txt_mean = self.scalers["txt_mean"]
            self.txt_scale = self.scalers["txt_scale"]

            self.nampm_model = NAMPMv2(EMBED_DIM, quality_dim=6, bottleneck=64, hidden_dim=64).to(self.device)
            self.nampm_model.load_state_dict(ck["state_dict"])
            self.nampm_model.eval()
            self.use_v2 = True
            self.vn_adapted = True
            self.nampm_th = max(0.45, float(ck.get("threshold", 0.45)))
            self.temperature = float(self.nampm_model.temperature.item())
            self.model_version = str(ck.get("version_id", "M8_NAM_PM_v2"))

            # Load OOD prototypes from base v2 checkpoint if live checkpoint omitted them
            if ck.get("proto_img") is not None:
                self.proto_img = np.asarray(ck["proto_img"], dtype=np.float32)
                self.proto_txt = np.asarray(ck["proto_txt"], dtype=np.float32)
            elif V2_BASE_CKPT.exists():
                bck = torch.load(V2_BASE_CKPT, map_location="cpu", weights_only=False)
                if bck.get("proto_img") is not None:
                    self.proto_img = np.asarray(bck["proto_img"], dtype=np.float32)
                    self.proto_txt = np.asarray(bck["proto_txt"], dtype=np.float32)
            print(
                f"[Workbench] Loaded NAM-PM v2 ({self.model_version}, temp={self.temperature:.3f}, "
                f"th={self.nampm_th:.2f}, CrossEncoder={self.reranker.available}, OCR={self.ocr.available})"
            )
        else:
            # Graceful fallback to v1 checkpoint if v2 hasn't been trained yet
            scalers = np.load(CHECKPOINT_DIR / "cue_scalers.npz")
            self.img_mean = scalers["img_mean"].astype(np.float32)
            self.img_scale = scalers["img_scale"].astype(np.float32)
            self.txt_mean = scalers["txt_mean"].astype(np.float32)
            self.txt_scale = scalers["txt_scale"].astype(np.float32)
            self.scalers = {
                "img_mean": self.img_mean, "img_scale": self.img_scale,
                "txt_mean": self.txt_mean, "txt_scale": self.txt_scale,
            }
            nampm_vn = CHECKPOINT_DIR / "M7_NAM_PM_VN.pt"
            nampm_ckpt = torch.load(nampm_vn if nampm_vn.exists() else (CHECKPOINT_DIR / "M7_NAM_PM_Full.pt"), map_location=self.device, weights_only=False)
            self.mu_txt = np.asarray(nampm_ckpt["mu_txt"], dtype=np.float32) if "mu_txt" in nampm_ckpt else None
            self.vn_adapted = nampm_vn.exists()
            self.nampm_th = max(0.50, float(nampm_ckpt["threshold"]))
            self.nampm_model = NAMPM(EMBED_DIM, 6, 256, use_quality_cues=True, use_cross_bridge=True).to(self.device)
            self.nampm_model.load_state_dict(nampm_ckpt["state_dict"])
            self.nampm_model.eval()
            self.model_version = "M7_NAM_PM_VN_v1"

        # Catalog storage (Lazada VN + Unlimited Live Data Lake items!)
        self._catalog_lock = threading.RLock()
        self.catalog_items: List[Dict[str, Any]] = []
        self.cat_e_img: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.cat_e_txt: np.ndarray = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.cat_q_img: np.ndarray = np.zeros((0, 6), dtype=np.float32)
        self.cat_q_txt: np.ndarray = np.zeros((0, 6), dtype=np.float32)
        self._load_or_build_catalog()

        # Live clips / Data Lake synchronization (unlimited storage, migrates legacy clips.json)
        self.clips: List[Dict[str, Any]] = self._load_clips()
        self._index_existing_clips()
        self._index_lake_only_items()

        self.active_pair: Dict[str, Optional[str]] = {"A": None, "B": None}
        self.active_target: Optional[Dict[str, Any]] = self.clips[0] if self.clips else None
        self.last_scan: Optional[Dict[str, Any]] = None
        self.last_cluster_export: List[Dict[str, Any]] = []
        self.pair_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._train_lock = threading.Lock()
        self.auto_train_enabled: bool = True
        self.auto_train_delta_pairs: int = 8
        st_init = self.lake.get_stats()
        self._last_auto_train_pairs: int = int(st_init.get("total_new_pairs", 0))
        self._last_human_pairs_trained: int = int(st_init.get("human_feedback_pairs", 0))
        self._consecutive_pseudo_promotes: int = 0

    def _promote_shadow_model(self, shadow_model: NAMPMv2, version_id: str) -> None:
        """Atomically swap live NAM-PM v2 model pointer (zero race conditions during concurrent inference) and persist checkpoint."""
        shadow_model.eval()
        self.nampm_model = shadow_model
        self.model_version = version_id
        self.temperature = float(shadow_model.temperature.item())
        tmp_ckpt = V2_LIVE_CKPT.with_suffix(".pt.tmp")
        torch.save(
            {
                "arch": "NAMPMv2",
                "version_id": self.model_version,
                "state_dict": {k: v.detach().cpu() for k, v in shadow_model.state_dict().items()},
                "threshold": float(self.nampm_th),
                "temperature": self.temperature,
                "scalers": self.scalers,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, V2_LIVE_CKPT)

    def _compute_ood_info(self, e_img: Optional[np.ndarray], e_txt: Optional[np.ndarray]) -> Dict[str, Any]:
        """Compute dynamic OOD scores using both T0 prototypes and newly mastered LiveDataLake prototypes."""
        l_img, l_txt = self.lake.get_learned_prototypes()
        return compute_effective_ood(e_img, e_txt, self.proto_img, self.proto_txt, l_img, l_txt)

    def maybe_trigger_auto_retrain(self, min_delta_pairs: Optional[int] = None) -> bool:
        """Non-blocking background Continual Learning trigger with anti-confirmation-bias guard & atomic model swap."""
        if not self.auto_train_enabled or not self.use_v2 or not REPLAY_BUFFER_PATH.exists():
            return False
        delta_req = int(min_delta_pairs if min_delta_pairs is not None else self.auto_train_delta_pairs)
        stats = self.lake.get_stats()
        total_pairs = int(stats.get("total_new_pairs", 0))
        n_human = int(stats.get("human_feedback_pairs", 0))
        has_new_human = n_human > self._last_human_pairs_trained

        # Anti-confirmation-bias scheduling:
        # - New human feedback triggers quickly (>=4 new pairs) and resets pseudo-only streak.
        # - Pure teacher_pseudo bursts require larger batch (>=max(delta_req, 12)) and pause after 3 consecutive
        #   pseudo-only promotions until human review arrives (prevents self-training drift!).
        if has_new_human:
            eff_delta = min(delta_req, 4)
        else:
            if self._consecutive_pseudo_promotes >= 3:
                return False
            eff_delta = max(delta_req, 12)

        if total_pairs - self._last_auto_train_pairs < eff_delta:
            return False
        n_pos = int(stats.get("positive_pairs", 0))
        n_neg = int(stats.get("negative_pairs", 0))
        if n_pos < 2 or n_neg < 2:
            return False
        if not self._train_lock.acquire(blocking=False):
            return False

        self._last_auto_train_pairs = total_pairs

        def _worker():
            try:
                shadow_model = copy.deepcopy(self.nampm_model).to(self.device)
                res = self.lake.run_incremental_update(
                    model=shadow_model,
                    scalers=self.scalers,
                    replay_buffer_path=REPLAY_BUFFER_PATH,
                    device=self.device,
                    epochs=12,
                    lr=5e-4,
                    min_new_pairs=4,
                )
                if res.get("updated"):
                    self._promote_shadow_model(shadow_model, res["version_id"])
                    if has_new_human:
                        self._last_human_pairs_trained = n_human
                        self._consecutive_pseudo_promotes = 0
                    else:
                        self._consecutive_pseudo_promotes += 1
                    print(
                        f"[AutoLearn] Promoted {self.model_version} "
                        f"(T0 AUC {res['t0_before']['auc']}->{res['t0_after']['auc']}, "
                        f"Tnew F1 {res['tnew_before']['f1']}->{res['tnew_after']['f1']}, "
                        f"holdout={res.get('used_internal_holdout')})",
                        flush=True,
                    )
                    self.cloud_sync.schedule_sync(reason=f"promote_{self.model_version}", immediate=True)
            except Exception as exc:
                print(f"[AutoLearn] Background update skipped: {exc}", flush=True)
            finally:
                self._train_lock.release()

        threading.Thread(target=_worker, daemon=True, name="nampm-auto-learn").start()
        return True

    def _center_txt(self, vecs: np.ndarray) -> np.ndarray:
        if self.use_v2 or self.mu_txt is None:
            return vecs.astype(np.float32)
        c = vecs - self.mu_txt
        norms = np.linalg.norm(c, axis=-1, keepdims=True)
        return np.where(norms > 1e-8, c / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

    def _center_txt_naive(self, vecs: np.ndarray) -> np.ndarray:
        if self.naive_mu_txt is None:
            return vecs.astype(np.float32)
        c = vecs - self.naive_mu_txt
        norms = np.linalg.norm(c, axis=-1, keepdims=True)
        return np.where(norms > 1e-8, c / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

    def _cache_pair_for_feedback(
        self,
        title_a: str,
        title_b: str,
        ocr_a: str,
        ocr_b: str,
        feat_blob: bytes,
        domain: str = "live",
    ) -> str:
        tok = f"pt_{uuid.uuid4().hex[:10]}"
        self.pair_cache[tok] = {
            "title_a": title_a,
            "title_b": title_b,
            "ocr_a": ocr_a,
            "ocr_b": ocr_b,
            "feat_blob": feat_blob,
            "domain": domain,
        }
        if len(self.pair_cache) > 96:
            self.pair_cache.popitem(last=False)
        return tok

    @torch.inference_mode()
    def encode_single(
        self,
        img: Image.Image,
        text: str,
        run_ocr: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_i = compute_image_quality_cues(img).astype(np.float32)
        if q_i[0] > 0.5 and self.use_v2:
            e_i = np.zeros((EMBED_DIM,), dtype=np.float32)
        else:
            e_i = self.extractor.encode_images([img])[0].astype(np.float32)

        clean_t = (text or "").strip()
        if run_ocr and q_i[0] < 0.5 and self.ocr.available:
            enriched_t, _ = self.ocr.augment_title(clean_t, img)
            if not clean_t and enriched_t:
                clean_t = enriched_t

        if self.multi_txt is not None:
            if not clean_t:
                e_t = np.zeros((EMBED_DIM,), dtype=np.float32)
            else:
                raw_t = self.multi_txt.encode([clean_t], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
                e_t = self._center_txt(raw_t)
        else:
            e_t = self.extractor.encode_texts([clean_t])[0].astype(np.float32)
        q_t = compute_text_quality_cues(clean_t).astype(np.float32)
        return e_i, e_t, q_i, q_t

    def _scale_q_img(self, q: np.ndarray) -> np.ndarray:
        if self.use_v2:
            return apply_domain_cue_scaler(q, self.img_mean, self.img_scale)
        return (q - self.img_mean) / self.img_scale

    def _scale_q_txt(self, q: np.ndarray) -> np.ndarray:
        if self.use_v2:
            return apply_domain_cue_scaler(q, self.txt_mean, self.txt_scale)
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
                items.append(
                    {
                        "id": f"vn_{r['product_id']}",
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

        self.catalog_items = items
        cache_path = CATALOG_CACHE_V2 if self.use_v2 else CATALOG_CACHE_V1
        cache_ok = False
        if cache_path.exists():
            try:
                z = np.load(cache_path, allow_pickle=False)
                if (
                    z["e_img"].shape[0] == len(items)
                    and int(z["multilingual"][0]) == (1 if self.multilingual_active else 0)
                    and int(z.get("v2_uncentered", np.array([0]))[0]) == (1 if self.use_v2 else 0)
                ):
                    self.cat_e_img = z["e_img"].astype(np.float32)
                    self.cat_e_txt = z["e_txt"].astype(np.float32)
                    self.cat_q_img = z["q_img"].astype(np.float32)
                    self.cat_q_txt = z["q_txt"].astype(np.float32)
                    cache_ok = True
            except Exception:
                cache_ok = False

        if not cache_ok and items:
            print(f"[Workbench] Indexing {len(items)} Lazada VN products ({'v2 uncentered' if self.use_v2 else 'v1'}) on {self.device}...")
            imgs = [Image.open(p).convert("RGB") for p, _ in valid_rows]
            txts = [t for _, t in valid_rows]
            e_img = self.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
            if self.multi_txt is not None:
                raw_t = self.multi_txt.encode(txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
                e_txt = raw_t if self.use_v2 else self._center_txt(raw_t)
            else:
                e_txt = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
            q_img = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
            q_txt = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)
            self.cat_e_img, self.cat_e_txt, self.cat_q_img, self.cat_q_txt = e_img, e_txt, q_img, q_txt
            np.savez_compressed(
                cache_path,
                e_img=e_img,
                e_txt=e_txt,
                q_img=q_img,
                q_txt=q_txt,
                multilingual=np.array([1 if self.multilingual_active else 0], dtype=np.int32),
                vn_adapted=np.array([1 if self.vn_adapted else 0], dtype=np.int32),
                v2_uncentered=np.array([1 if self.use_v2 else 0], dtype=np.int32),
            )
            print(f"[Workbench] Saved catalog index cache to {cache_path.name}.")

    def _append_catalog_vector(self, meta: Dict[str, Any], e_i: np.ndarray, e_t: np.ndarray, q_i: np.ndarray, q_t: np.ndarray) -> None:
        with self._catalog_lock:
            self.catalog_items.append(meta)
            self.cat_e_img = np.vstack([self.cat_e_img, e_i[None, :]]) if len(self.cat_e_img) else e_i[None, :]
            self.cat_e_txt = np.vstack([self.cat_e_txt, e_t[None, :]]) if len(self.cat_e_txt) else e_t[None, :]
            self.cat_q_img = np.vstack([self.cat_q_img, q_i[None, :]]) if len(self.cat_q_img) else q_i[None, :]
            self.cat_q_txt = np.vstack([self.cat_q_txt, q_t[None, :]]) if len(self.cat_q_txt) else q_t[None, :]

    def _snapshot_catalog(self) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Thread-safe atomic snapshot of catalog metadata and embedding matrices for lock-free concurrent search."""
        with self._catalog_lock:
            return (
                list(self.catalog_items),
                self.cat_e_img,
                self.cat_e_txt,
                self.cat_q_img,
                self.cat_q_txt,
            )

    def _index_existing_clips(self) -> None:
        existing_ids = {it["id"] for it in self.catalog_items}
        for item in self.clips:
            if item["id"] in existing_ids:
                continue
            try:
                im = Image.open(item["image_path"]).convert("RGB")
                e_i, e_t, q_i, q_t = self.encode_single(im, item["title"])
                ood = compute_ood_score(e_i, e_t, self.proto_img, self.proto_txt)
                self._append_catalog_vector(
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
                    },
                    e_i, e_t, q_i, q_t,
                )
                # Sync legacy clips into unlimited Live Data Lake
                self.lake.ingest_item(
                    item_id=item["id"],
                    title=item["title"],
                    e_img=e_i, e_txt=e_t, q_img=q_i, q_txt=q_t,
                    price=item.get("price", ""),
                    source=item.get("source", "Trình duyệt"),
                    page_url=item.get("page_url", ""),
                    category="extension_clip",
                    variants=item.get("variants") or [],
                    image_path=item["image_path"],
                    image_url=item["image_url"],
                    ood_score=ood,
                )
            except Exception:
                continue

    def _index_lake_only_items(self) -> None:
        """Index any persisted items from the unlimited SQLite Live Data Lake not already in memory."""
        existing_ids = {it["id"] for it in self.catalog_items}
        for row in self.lake.list_items(limit=2000):
            if row["item_id"] in existing_ids:
                continue
            if row["e_img"] is None or row["e_txt"] is None:
                continue
            self._append_catalog_vector(
                {
                    "id": row["item_id"],
                    "raw_id": row["item_id"],
                    "title": row["title"],
                    "alt_title": row["title"],
                    "category": row["category"] or "live_ingested",
                    "category_label": row["source"] or CATEGORY_LABELS.get(row["category"], "Dữ liệu mới"),
                    "image_url": row["image_url"] or "",
                    "alt_image_url": row["image_url"] or "",
                    "image_path": row["image_path"] or "",
                    "alt_image_path": row["image_path"] or "",
                    "source": row["source"] or "Live Lake",
                    "price": row["price"] or "",
                    "page_url": row["page_url"] or "",
                    "variants": row["variants"] or [],
                    "ocr_text": row["ocr_text"] or "",
                },
                row["e_img"], row["e_txt"],
                row["q_img"] if row["q_img"] is not None else np.zeros(6, dtype=np.float32),
                row["q_txt"] if row["q_txt"] is not None else np.zeros(6, dtype=np.float32),
            )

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
        clean_url = _sanitize_http_url(page_url)
        clean_price = (price or "").strip()
        clean_source = (source or "Trình duyệt").strip()
        clean_variants = [str(v).strip() for v in (variants or []) if str(v).strip()][:20]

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

        ocr_txt = ""
        if self.ocr.available and compute_image_quality_cues(im_save)[0] < 0.5:
            ocr_txt = self.ocr.extract_text(im_save, filter_promo=True)["clean_text"]

        item = {
            "id": cid,
            "title": clean_title,
            "ocr_text": ocr_txt,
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
        # Unlimited persistence in Live Data Lake (removed old 150-item cap!)
        self.clips.insert(0, item)
        self._save_clips()

        e_i, e_t, q_i, q_t = self.encode_single(im_save, item["title"])
        ood = compute_ood_score(e_i, e_t, self.proto_img, self.proto_txt)
        item["ood_score"] = ood

        self.lake.ingest_item(
            item_id=cid,
            title=item["title"],
            e_img=e_i, e_txt=e_t, q_img=q_i, q_txt=q_t,
            ocr_text=ocr_txt,
            price=clean_price,
            source=clean_source,
            page_url=clean_url,
            category="extension_clip",
            variants=clean_variants,
            image_path=str(fpath),
            image_url=item["image_url"],
            ood_score=ood,
        )

        if add_to_catalog:
            self._append_catalog_vector(
                {
                    "id": cid,
                    "raw_id": cid,
                    "title": item["title"],
                    "alt_title": item["title"],
                    "ocr_text": ocr_txt,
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
                },
                e_i, e_t, q_i, q_t,
            )
        return item

    def add_clips_batch(
        self,
        raw_items: List[Dict[str, Any]],
        auto_harvest: bool = True,
        save_to_inbox: bool = True,
    ) -> Dict[str, Any]:
        """Parallel-fetch images, persist unlimited batch into Live Data Lake, and auto-harvest training pairs."""
        with self._catalog_lock:
            existing_keys = {(c["title"].strip().lower(), c.get("page_url", "").strip()) for c in self.clips}
            for c in self.catalog_items:
                if c.get("category") in ("extension_clip", "live_ingested"):
                    existing_keys.add((c["title"].strip().lower(), c.get("page_url", "").strip()))
        to_fetch = []
        for it in raw_items[:45]:
            t = (it.get("title") or "").strip()
            u = (it.get("page_url") or "").strip()
            if not t or (t.lower(), u) in existing_keys:
                continue
            existing_keys.add((t.lower(), u))
            to_fetch.append(it)

        if not to_fetch:
            return {"added": 0, "catalog_size": len(self.catalog_items), "clips_count": len(self.clips), "harvested": 0}

        def _fetch(it: Dict[str, Any]):
            im = _decode_data_url_or_fetch(it.get("image_data"), it.get("image_url"))
            if im is None:
                im = make_missing_image((224, 224))
            return it, im

        fetched = []
        with ThreadPoolExecutor(max_workers=10) as pool:
            for res in pool.map(_fetch, to_fetch):
                if res is not None:
                    fetched.append(res)

        imgs, txts, new_records = [], [], []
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
                "page_url": _sanitize_http_url(it.get("page_url")),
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
        q_i = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
        if self.use_v2:
            for k in range(len(imgs)):
                if q_i[k, 0] > 0.5:
                    e_i[k] = 0.0
        if self.multi_txt is not None:
            raw_t = self.multi_txt.encode(txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            e_t = self._center_txt(raw_t)
        else:
            e_t = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
        q_t = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)

        if save_to_inbox:
            with self._catalog_lock:
                for rec in reversed(new_records):
                    self.clips.insert(0, rec)
                self._save_clips()

        lake_batch_items = []
        for idx, rec in enumerate(new_records):
            ood = compute_ood_score(e_i[idx], e_t[idx], self.proto_img, self.proto_txt)
            self.lake.ingest_item(
                item_id=rec["id"],
                title=rec["title"],
                e_img=e_i[idx], e_txt=e_t[idx], q_img=q_i[idx], q_txt=q_t[idx],
                price=rec["price"],
                source=rec["source"],
                page_url=rec["page_url"],
                category="extension_clip",
                image_path=rec["image_path"],
                image_url=rec["image_url"],
                ood_score=ood,
            )
            lake_batch_items.append(
                {
                    "title": rec["title"],
                    "e_img": e_i[idx], "e_txt": e_t[idx],
                    "q_img": q_i[idx], "q_txt": q_t[idx],
                }
            )
            self._append_catalog_vector(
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
                },
                e_i[idx], e_t[idx], q_i[idx], q_t[idx],
            )

        harvest_info = {"harvested_total": 0, "harvested_pos": 0, "harvested_neg": 0}
        if auto_harvest and len(lake_batch_items) >= 2:
            harvest_info = self.lake.harvest_weak_pairs(lake_batch_items, self.reranker, domain="live_batch_ingest", max_pairs=40)

        return {
            "added": len(new_records),
            "catalog_size": len(self.catalog_items),
            "clips_count": len(self.clips),
            "lake_items": self.lake.get_stats()["lake_items"],
            "harvested": harvest_info["harvested_total"],
            "harvest_detail": harvest_info,
        }

    def _run_nampm_batch(
        self,
        e_i1: np.ndarray, e_i2: np.ndarray,
        e_t1: np.ndarray, e_t2: np.ndarray,
        q_i1: np.ndarray, q_i2: np.ndarray,
        q_t1: np.ndarray, q_t2: np.ndarray,
        cf: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        ti1 = torch.from_numpy(e_i1).to(self.device)
        ti2 = torch.from_numpy(e_i2).to(self.device)
        tt1 = torch.from_numpy(e_t1).to(self.device)
        tt2 = torch.from_numpy(e_t2).to(self.device)
        tqi1 = torch.from_numpy(self._scale_q_img(q_i1)).to(self.device)
        tqi2 = torch.from_numpy(self._scale_q_img(q_i2)).to(self.device)
        tqt1 = torch.from_numpy(self._scale_q_txt(q_t1)).to(self.device)
        tqt2 = torch.from_numpy(self._scale_q_txt(q_t2)).to(self.device)

        # Capture current model pointer once so atomic hot-swap mid-request never mixes weights
        model_ref = self.nampm_model
        if self.use_v2:
            tcf = torch.from_numpy(cf).to(self.device) if cf is not None else None
            out = model_ref(ti1, ti2, tt1, tt2, tqi1, tqi2, tqt1, tqt2, tcf)
            probs = out["prob"].cpu().numpy()
            unc = out["uncertainty"].cpu().numpy()
            dis = out["disagreement"].cpu().numpy()
        else:
            out = model_ref(ti1, ti2, tt1, tt2, tqi1, tqi2, tqt1, tqt2)
            probs = torch.sigmoid(out["logit"]).cpu().numpy()
            p_cl = np.clip(probs, 1e-6, 1.0 - 1e-6)
            unc = -(p_cl * np.log(p_cl) + (1.0 - p_cl) * np.log(1.0 - p_cl)) / 0.69314718
            dis = np.zeros_like(probs)

        return {
            "prob": probs,
            "logit": out["logit"].cpu().numpy(),
            "branch_img_prob": torch.sigmoid(out["logit_img"]).cpu().numpy(),
            "branch_txt_prob": torch.sigmoid(out["logit_txt"]).cpu().numpy(),
            "g_img": out["g_img"].cpu().numpy(),
            "g_txt": out["g_txt"].cpu().numpy(),
            "g_cross": out["g_cross"].cpu().numpy(),
            "uncertainty": unc,
            "disagreement": dis,
        }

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

        # Packaging OCR rescue via smart Information-Density trigger (short OR long spam-heavy vague titles!)
        ocr_q = ""
        eff_txt_q = txt_q
        if self.ocr.available and should_run_ocr(txt_q, img_missing=bool(compute_image_quality_cues(im_q)[0] > 0.5)):
            eff_txt_q, ocr_q = self.ocr.augment_title(txt_q, im_q)

        e_i, e_t, q_i, q_t = self.encode_single(im_q, eff_txt_q)
        ood_info = self._compute_ood_info(e_i, e_t)
        query_ood = ood_info["effective_ood"]
        t_enc = (time.perf_counter() - t0) * 1000.0

        # Stage 1: Thread-safe atomic snapshot + Hybrid 3-Channel Retrieval (Visual + Dynamically-Centered Text + Fast Canonical Lexical Recall)
        t1 = time.perf_counter()
        cat_items, cat_e_img, cat_e_txt, cat_q_img, cat_q_txt = self._snapshot_catalog()
        n_cat = len(cat_items)
        sim_i = cat_e_img @ e_i if n_cat else np.zeros((0,), dtype=np.float32)
        sim_t = cat_e_txt @ e_t if n_cat else np.zeros((0,), dtype=np.float32)
        if len(cat_e_txt) > 2 and float(np.linalg.norm(e_t)) > 1e-5:
            mu_live = cat_e_txt.mean(axis=0)
            cat_c = cat_e_txt - mu_live
            cat_c = cat_c / np.maximum(np.linalg.norm(cat_c, axis=-1, keepdims=True), 1e-8)
            q_c = e_t - mu_live
            q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-8)
            sim_t_retr = cat_c @ q_c
        else:
            sim_t_retr = sim_t

        # Fast canonical lexical recall (<2ms across 1,500 items): rescues SKU codes buried inside spam + banner noise!
        sim_lex = np.zeros((n_cat,), dtype=np.float32)
        q_canon = canonicalize_vn_title(eff_txt_q)
        q_toks = {t for t in q_canon.split() if len(t) >= 2}
        if q_toks:
            for ci_idx, it in enumerate(cat_items):
                c_toks = it.get("_canon_toks")
                if c_toks is None:
                    c_toks = {t for t in canonicalize_vn_title(it["title"]).split() if len(t) >= 2}
                    it["_canon_toks"] = c_toks
                if c_toks:
                    inter = q_toks & c_toks
                    if inter:
                        # Weight alphanumeric SKU tokens higher
                        score_l = sum(2.5 if (any(ch.isdigit() for ch in w) and any(ch.isalpha() for ch in w)) else 1.0 for w in inter)
                        sim_lex[ci_idx] = score_l / max(min(len(q_toks), len(c_toks)), 1)

        if q_i[0] > 0.5:
            stage1_score = 0.65 * sim_t_retr + 0.35 * sim_lex
        elif q_t[0] > 0.5:
            stage1_score = sim_i
        else:
            stage1_score = 0.40 * sim_i + 0.38 * sim_t_retr + 0.22 * sim_lex

        cand_k = min(36, n_cat)
        # Union of top combined, top visual, top centered-text, and top lexical candidates!
        pool_idx: List[int] = []
        seen_c: set = set()
        for arr, lim in [(stage1_score, 18), (sim_i, 10), (sim_t_retr, 10), (sim_lex, 10)]:
            if len(arr) == 0:
                continue
            for idx in np.argsort(-arr)[: lim + 2]:
                ii = int(idx)
                if ii in seen_c:
                    continue
                if exclude_id and cat_items[ii]["id"] == exclude_id:
                    continue
                seen_c.add(ii)
                pool_idx.append(ii)
                if len(pool_idx) >= cand_k:
                    break
            if len(pool_idx) >= cand_k:
                break
        cand_idx = pool_idx[:cand_k]
        t_stage1 = (time.perf_counter() - t1) * 1000.0

        # Stage 2: Multilingual Cross-Encoder + Batched NAM-PM v2 + Naive Baseline
        t2 = time.perf_counter()
        B = len(cand_idx)
        cand_titles = [cat_items[c]["title"] for c in cand_idx]
        ce_list = self.reranker.score_pairs([(eff_txt_q, ct) for ct in cand_titles], batch_size=32, symmetric=True)
        cf_np = np.stack([_pack_cf(c) for c in ce_list], axis=0) if B > 0 else np.zeros((0, 6), dtype=np.float32)

        e_i1_np = np.repeat(e_i[None, :], B, axis=0)
        e_t1_np = np.repeat(e_t[None, :], B, axis=0)
        q_i1_np = np.repeat(q_i[None, :], B, axis=0)
        q_t1_np = np.repeat(q_t[None, :], B, axis=0)
        e_i2_np = cat_e_img[cand_idx]
        e_t2_np = cat_e_txt[cand_idx]
        q_i2_np = cat_q_img[cand_idx]
        q_t2_np = cat_q_txt[cand_idx]

        nam_out = self._run_nampm_batch(e_i1_np, e_i2_np, e_t1_np, e_t2_np, q_i1_np, q_i2_np, q_t1_np, q_t2_np, cf_np)
        p_nam = nam_out["prob"]
        g_img = nam_out["g_img"]
        g_txt = nam_out["g_txt"]
        g_cross = nam_out["g_cross"]
        unc_arr = nam_out["uncertainty"]
        dis_arr = nam_out["disagreement"]

        out_naive = self.naive_model(
            torch.from_numpy(e_i1_np).to(self.device),
            torch.from_numpy(e_i2_np).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t1_np)).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t2_np)).to(self.device),
        )
        p_naive = torch.sigmoid(out_naive["logit"]).cpu().numpy()
        t_stage2 = (time.perf_counter() - t2) * 1000.0

        # Stage 3: Domain-Agnostic SKU Attribute, Learned Brands & Episodic Memory Audit
        cand_cos_i = sim_i[cand_idx]
        cand_cos_t = sim_t[cand_idx]
        qca_sim = g_img * cand_cos_i + g_txt * cand_cos_t
        learned_brands = self.lake.discover_emerging_brands()

        calibrated_p = np.zeros(B, dtype=np.float32)
        audits: List[Dict[str, Any]] = []
        precedents: List[Dict[str, Any]] = []
        for k_i in range(B):
            c_idx = cand_idx[k_i]
            meta = cat_items[c_idx]
            cand_im = None
            if float(p_nam[k_i]) >= 0.30 and meta.get("image_path") and Path(meta["image_path"]).exists():
                try:
                    cand_im = Image.open(meta["image_path"]).convert("RGB")
                except Exception:
                    cand_im = None
            aud = verify_sku_consistency(
                eff_txt_q,
                meta["title"],
                img_a=im_q if q_i[0] < 0.5 else None,
                img_b=cand_im,
                cos_txt=float(cand_cos_t[k_i]),
                variants_a=query_variants,
                variants_b=meta.get("variants") or None,
                ocr_a=ocr_q,
                ocr_b=meta.get("ocr_text", ""),
                learned_brands=learned_brands,
            )
            audits.append(aud)
            p_eff = float(p_nam[k_i])
            if aud.get("matched_variant") and not aud["has_conflict"]:
                ce_v = self.reranker.score_one(aud["effective_title_a"], aud["effective_title_b"])
                p_eff = max(p_eff, min(0.92, 0.40 * max(0.50, float(cand_cos_i[k_i])) + 0.60 * ce_v["combined_text_prob"] + 0.10))
            p_c = apply_sku_calibration(p_eff, aud)
            prec = self.lake.recall_precedent(e_t, e_t2_np[k_i], eff_txt_q, meta["title"])
            if prec.get("matched"):
                p_c = apply_precedent_memory(p_c, prec, has_sku_conflict=aud["has_conflict"])
            precedents.append(prec)
            calibrated_p[k_i] = p_c

        rank_score = calibrated_p + 0.12 * qca_sim
        rank_order = np.argsort(-rank_score)[:top_k]
        results = []
        for rank_pos, r_i in enumerate(rank_order):
            ri = int(r_i)
            c_idx = cand_idx[ri]
            meta = cat_items[c_idx]
            prob_neural = float(p_nam[ri])
            prob_n = float(calibrated_p[ri])
            prob_v = float(p_naive[ri])
            unc_v = float(unc_arr[ri])
            dis_v = float(dis_arr[ri])
            aud = audits[ri]
            blob = pack_pair_feature_dict(
                e_i1_np[ri], e_i2_np[ri], e_t1_np[ri], e_t2_np[ri],
                q_i1_np[ri], q_i2_np[ri], q_t1_np[ri], q_t2_np[ri],
                cf_np[ri],
            )
            ptok = self._cache_pair_for_feedback(
                eff_txt_q or "(Ảnh không tiêu đề)", meta["title"], ocr_q, meta.get("ocr_text", ""), blob, domain="search"
            )
            # Auto-enqueue top-1 candidate into Active Learning queue if uncertain or OOD!
            if rank_pos == 0 and (unc_v >= 0.42 or query_ood >= 0.48 or dis_v >= 0.40):
                self.lake.log_uncertain_pair(
                    title_a=eff_txt_q or "(Ảnh không tiêu đề)",
                    title_b=meta["title"],
                    feat_blob=blob,
                    pred_prob=prob_n,
                    uncertainty=unc_v,
                    ood_score=query_ood,
                    disagreement=dis_v,
                    ocr_a=ocr_q,
                    ocr_b=meta.get("ocr_text", ""),
                    img_b_url=meta["image_url"],
                    domain=meta.get("category", "search"),
                )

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
                    "ce_prob": round(float(ce_list[ri]["ce_prob"]), 4),
                    "lexical_score": round(float(ce_list[ri]["lexical_score"]), 4),
                    "uncertainty": round(unc_v, 4),
                    "ood_score": round(query_ood, 4),
                    "t0_ood_score": round(ood_info["t0_ood"], 4),
                    "domain_mastered": ood_info["domain_mastered"],
                    "is_ood": bool(query_ood >= 0.48),
                    "precedent_recall": precedents[ri] if precedents[ri].get("matched") else None,
                    "pair_token": ptok,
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
                "ocr_text": ocr_q,
                "processed_image": _img_to_data_url(im_q, max_side=360),
                "img_noise": img_noise,
                "txt_noise": txt_noise,
                "ood_score": round(query_ood, 4),
                "t0_ood_score": round(ood_info["t0_ood"], 4),
                "domain_mastered": ood_info["domain_mastered"],
                "is_ood": bool(query_ood >= 0.48),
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
                "model_version": self.model_version,
                "cross_encoder_active": self.reranker.available,
                "ocr_active": self.ocr.available,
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

        # Part 2A: Smart Information-Density Packaging OCR (runs on missing, short, OR long spam-heavy vague titles!)
        ocr_a, ocr_b = "", ""
        eff_ta, eff_tb = t_a, t_b
        if self.ocr.available:
            if should_run_ocr(t_a, img_missing=bool(compute_image_quality_cues(im_a)[0] > 0.5)):
                eff_ta, ocr_a = self.ocr.augment_title(t_a, im_a)
            if should_run_ocr(t_b, img_missing=bool(compute_image_quality_cues(im_b)[0] > 0.5)):
                eff_tb, ocr_b = self.ocr.augment_title(t_b, im_b)

        e_i1, e_t1, q_i1, q_t1 = self.encode_single(im_a, eff_ta)
        e_i2, e_t2, q_i2, q_t2 = self.encode_single(im_b, eff_tb)

        t1 = time.perf_counter()
        # Part 2B: Multilingual Cross-Encoder + Lexical Alignment
        ce_info = self.reranker.score_one(eff_ta, eff_tb, symmetric=True)
        cf_np = _pack_cf(ce_info)[None, :]

        nam_out = self._run_nampm_batch(
            e_i1[None, :], e_i2[None, :], e_t1[None, :], e_t2[None, :],
            q_i1[None, :], q_i2[None, :], q_t1[None, :], q_t2[None, :],
            cf_np,
        )
        p_nam = float(nam_out["prob"][0])
        p_img_aux = float(nam_out["branch_img_prob"][0])
        p_txt_aux = float(nam_out["branch_txt_prob"][0])
        g_img = float(nam_out["g_img"][0])
        g_txt = float(nam_out["g_txt"][0])
        g_cross = float(nam_out["g_cross"][0])
        uncertainty = float(nam_out["uncertainty"][0])
        disagreement = float(nam_out["disagreement"][0])

        out_naive = self.naive_model(
            torch.from_numpy(e_i1[None, :]).to(self.device),
            torch.from_numpy(e_i2[None, :]).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t1[None, :])).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t2[None, :])).to(self.device),
        )
        p_naive = float(torch.sigmoid(out_naive["logit"]).item())

        cos_img = float(np.dot(e_i1, e_i2))
        cos_txt = float(np.dot(e_t1, e_t2))
        ood_info_a = self._compute_ood_info(e_i1, e_t1)
        ood_info_b = self._compute_ood_info(e_i2, e_t2)
        pair_ood = round(max(ood_info_a["effective_ood"], ood_info_b["effective_ood"]), 4)
        pair_t0_ood = round(max(ood_info_a["t0_ood"], ood_info_b["t0_ood"]), 4)
        pair_domain_mastered = bool(ood_info_a["domain_mastered"] or ood_info_b["domain_mastered"])

        # Part 3: Domain-Agnostic SKU Verification (fused with OCR + Zero-Shot & Learned Brands!)
        learned_brands = self.lake.discover_emerging_brands()
        sku_audit = verify_sku_consistency(
            t_a, t_b,
            img_a=im_a if q_i1[0] < 0.5 else None,
            img_b=im_b if q_i2[0] < 0.5 else None,
            cos_txt=cos_txt,
            variants_a=variants_a,
            variants_b=variants_b,
            ocr_a=ocr_a,
            ocr_b=ocr_b,
            learned_brands=learned_brands,
        )

        p_effective = p_nam
        if sku_audit.get("matched_variant") and not sku_audit["has_conflict"]:
            ce_v = self.reranker.score_one(sku_audit["effective_title_a"], sku_audit["effective_title_b"], symmetric=True)
            if ce_v["combined_text_prob"] >= 0.50:
                p_effective = max(p_nam, min(0.92, 0.35 * max(0.50, cos_img) + 0.65 * ce_v["combined_text_prob"] + 0.10))

        p_nam_final = apply_sku_calibration(p_effective, sku_audit)

        # Instant 1-Shot Episodic Memory Recall from Human-Verified Precedents
        precedent = self.lake.recall_precedent(e_t1, e_t2, t_a or eff_ta, t_b or eff_tb)
        if precedent.get("matched"):
            p_nam_final = apply_precedent_memory(p_nam_final, precedent, has_sku_conflict=sku_audit["has_conflict"])

        # Cache pair feature blob for 1-click Human-in-the-Loop feedback + auto-queue if uncertain/OOD
        blob = pack_pair_feature_dict(e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2, cf_np[0])
        pair_token = self._cache_pair_for_feedback(t_a or ocr_a, t_b or ocr_b, ocr_a, ocr_b, blob, domain="compare")
        if uncertainty >= 0.38 or pair_ood >= 0.48 or disagreement >= 0.38:
            self.lake.log_uncertain_pair(
                title_a=t_a or ocr_a or "(Sản phẩm A)",
                title_b=t_b or ocr_b or "(Sản phẩm B)",
                feat_blob=blob,
                pred_prob=p_nam_final,
                uncertainty=uncertainty,
                ood_score=pair_ood,
                disagreement=disagreement,
                ocr_a=ocr_a,
                ocr_b=ocr_b,
                domain="compare",
            )

        infer_ms = (time.perf_counter() - t1) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "pair_token": pair_token,
            "model_version": self.model_version,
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
                "uncertainty": round(uncertainty, 4),
                "disagreement": round(disagreement, 4),
                "ood_score": pair_ood,
                "t0_ood_score": pair_t0_ood,
                "domain_mastered": pair_domain_mastered,
                "is_ood": bool(pair_ood >= 0.48),
            },
            "precedent_recall": precedent if precedent.get("matched") else None,
            "cross_encoder": ce_info,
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
                "ocr_text": ocr_a,
                "image": _img_to_data_url(im_a, max_side=420),
            },
            "processed_b": {
                "title": t_b if t_b else "(Tiêu đề trống)",
                "ocr_text": ocr_b,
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
        save_to_lake: bool = True,
    ) -> Dict[str, Any]:
        """Directly score ALL visible product cards on a live marketplace search page against `target`."""
        t0 = time.perf_counter()
        target_img = Image.open(target["image_path"]).convert("RGB") if target.get("image_path") and Path(target["image_path"]).exists() else make_missing_image((224, 224))
        target_title = target["title"]
        target_variants = target.get("variants") or []
        e_i1, e_t1, q_i1, q_t1 = self.encode_single(target_img, target_title)

        def _fetch(it: Dict[str, Any]):
            t = (it.get("title") or "").strip()
            if not t:
                return None
            im = _decode_data_url_or_fetch(it.get("image_data"), it.get("image_url"))
            if im is None:
                im = make_missing_image((224, 224))
            return it, im

        fetched, seen_keys = [], set()
        for it in raw_items[:65]:
            k = ((it.get("title") or "").strip().lower()[:45], (it.get("page_url") or "").strip())
            if k in seen_keys:
                continue
            seen_keys.add(k)
            fetched.append(it)

        loaded = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            for r in pool.map(_fetch, fetched):
                if r is not None:
                    loaded.append(r)

        if not loaded:
            return {"target": target, "total_scanned": 0, "matched_count": 0, "results": [], "elapsed_ms": 0}

        imgs = [im for _, im in loaded]
        txts = [(it.get("title") or "").strip() for it, _ in loaded]
        e_i2_np = self.extractor.encode_images(imgs, batch_size=32).astype(np.float32)
        q_i2_np = np.stack([compute_image_quality_cues(im) for im in imgs]).astype(np.float32)
        if self.use_v2:
            for k in range(len(imgs)):
                if q_i2_np[k, 0] > 0.5:
                    e_i2_np[k] = 0.0
        if self.multi_txt is not None:
            raw_t = self.multi_txt.encode(txts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            e_t2_np = self._center_txt(raw_t)
        else:
            e_t2_np = self.extractor.encode_texts(txts, batch_size=64).astype(np.float32)
        q_t2_np = np.stack([compute_text_quality_cues(t) for t in txts]).astype(np.float32)

        B = len(loaded)
        ce_list = self.reranker.score_pairs([(target_title, t) for t in txts], batch_size=32, symmetric=True)
        cf_np = np.stack([_pack_cf(c) for c in ce_list], axis=0)

        e_i1_rep = np.repeat(e_i1[None, :], B, axis=0)
        e_t1_rep = np.repeat(e_t1[None, :], B, axis=0)
        q_i1_rep = np.repeat(q_i1[None, :], B, axis=0)
        q_t1_rep = np.repeat(q_t1[None, :], B, axis=0)

        nam_out = self._run_nampm_batch(e_i1_rep, e_i2_np, e_t1_rep, e_t2_np, q_i1_rep, q_i2_np, q_t1_rep, q_t2_np, cf_np)
        p_nam = nam_out["prob"]
        g_img = nam_out["g_img"]
        g_txt = nam_out["g_txt"]
        g_cross = nam_out["g_cross"]
        unc_arr = nam_out["uncertainty"]

        out_naive = self.naive_model(
            torch.from_numpy(e_i1_rep).to(self.device),
            torch.from_numpy(e_i2_np).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t1_rep)).to(self.device),
            torch.from_numpy(self._center_txt_naive(e_t2_np)).to(self.device),
        )
        p_naive = torch.sigmoid(out_naive["logit"]).cpu().numpy()

        sim_i = e_i2_np @ e_i1
        sim_t = e_t2_np @ e_t1
        target_ood = self._compute_ood_info(e_i1, e_t1)["effective_ood"]
        learned_brands = self.lake.discover_emerging_brands()

        scored = []
        lake_items_added = 0
        lake_pairs_added = 0
        auto_neg_budget = 10
        for idx, (it, im) in enumerate(loaded):
            title = txts[idx]
            aud = verify_sku_consistency(
                target_title, title,
                img_a=target_img,
                img_b=im if q_i2_np[idx, 0] < 0.5 else None,
                cos_txt=float(sim_t[idx]),
                variants_a=target_variants,
                variants_b=it.get("variants") or None,
                learned_brands=learned_brands,
            )
            p_eff = float(p_nam[idx])
            ce_p = float(ce_list[idx]["ce_prob"])
            comb_txt_p = float(ce_list[idx]["combined_text_prob"])
            cos_i_val = float(sim_i[idx])
            cos_t_val = float(sim_t[idx])
            img_missing_b = bool(q_i2_np[idx, 0] > 0.5)

            # In live marketplace scans, lazy-loaded cards may lack an image or have a different promo cover:
            # rescue clear text+lexical matches via Cross-Encoder when there is NO SKU conflict!
            if not aud["has_conflict"]:
                if aud.get("matched_variant"):
                    p_eff = max(p_eff, min(0.92, 0.35 * max(0.50, cos_i_val) + 0.65 * comb_txt_p + 0.10))
                elif img_missing_b and (ce_p >= 0.55 or comb_txt_p >= 0.52):
                    p_eff = max(p_eff, min(0.88, 0.75 * comb_txt_p + 0.25 * max(0.0, cos_t_val)))
                elif ce_p >= 0.65 and comb_txt_p >= 0.55 and (cos_i_val >= 0.52 or img_missing_b):
                    p_eff = max(p_eff, min(0.86, 0.55 * comb_txt_p + 0.35 * max(0.45, cos_i_val) + 0.08))

            p_cal = apply_sku_calibration(p_eff, aud)
            prec = self.lake.recall_precedent(e_t1, e_t2_np[idx], target_title, title)
            if prec.get("matched"):
                p_cal = apply_precedent_memory(p_cal, prec, has_sku_conflict=aud["has_conflict"])
            is_exact = bool((not aud["has_conflict"]) and p_cal >= min(0.44, self.nampm_th))
            is_similar = bool(
                (not is_exact)
                and (not aud["has_conflict"])
                and (
                    p_cal >= 0.30
                    or (ce_p >= 0.55 and comb_txt_p >= 0.48)
                )
            )
            match_tier = "exact" if is_exact else ("similar" if is_similar else ("conflict" if aud["has_conflict"] else "other"))
            blob = pack_pair_feature_dict(
                e_i1, e_i2_np[idx], e_t1, e_t2_np[idx],
                q_i1, q_i2_np[idx], q_t1, q_t2_np[idx],
                cf_np[idx],
            )
            ptok = self._cache_pair_for_feedback(target_title, title, "", "", blob, domain="live_scan")
            if float(unc_arr[idx]) >= 0.45:
                self.lake.log_uncertain_pair(
                    title_a=target_title, title_b=title, feat_blob=blob,
                    pred_prob=p_cal, uncertainty=float(unc_arr[idx]), ood_score=target_ood, domain="live_scan",
                )
            p_raw = (it.get("price") or "").strip()

            # Zero-cost Live Data Lake auto-ingestion + Teacher pair harvesting (reuses GPU embeddings!)
            if save_to_lake:
                item_ood = compute_ood_score(e_i2_np[idx], e_t2_np[idx], self.proto_img, self.proto_txt)
                ing = self.lake.ingest_item(
                    item_id=f"live_{uuid.uuid4().hex[:8]}",
                    title=title,
                    e_img=e_i2_np[idx],
                    e_txt=e_t2_np[idx],
                    q_img=q_i2_np[idx],
                    q_txt=q_t2_np[idx],
                    price=p_raw,
                    source=(it.get("source") or "Shopee").strip(),
                    page_url=(it.get("page_url") or "").strip(),
                    category="live_ingested",
                    variants=it.get("variants") or [],
                    image_url=(it.get("image_url") or "").strip(),
                    ood_score=item_ood,
                )
                if ing.get("inserted"):
                    lake_items_added += 1

                if is_exact and p_cal >= 0.72 and ce_p >= 0.60 and not aud["has_conflict"]:
                    self.lake.submit_feedback(
                        title_a=target_title,
                        title_b=title,
                        label=1,
                        feat_blob=blob,
                        domain="live_scan",
                        note=f"Auto-harvested positive from live Shopee/Lazada scan (p={p_cal:.2f}, ce={ce_p:.2f})",
                        source="teacher_pseudo",
                        confidence=p_cal,
                        weight=1.0,
                    )
                    lake_pairs_added += 1
                elif auto_neg_budget > 0 and (aud["has_conflict"] or (p_cal <= 0.12 and ce_p <= 0.25)):
                    reason = aud["conflicts"][0]["title"] if aud["has_conflict"] else f"low_sim={p_cal:.2f}"
                    self.lake.submit_feedback(
                        title_a=target_title,
                        title_b=title,
                        label=0,
                        feat_blob=blob,
                        domain="live_scan",
                        note=f"Auto-harvested hard negative from live scan ({reason})",
                        source="teacher_pseudo",
                        confidence=1.0 - p_cal,
                        weight=1.1 if aud["has_conflict"] else 0.9,
                    )
                    lake_pairs_added += 1
                    auto_neg_budget -= 1
            scored.append(
                {
                    "id": f"live_{idx}",
                    "title": title,
                    "price": p_raw,
                    "price_num": parse_price_vnd(p_raw),
                    "sold": (it.get("sold") or "").strip(),
                    "location": (it.get("location") or "").strip(),
                    "source": (it.get("source") or "Sàn TMĐT").strip(),
                    "category_label": f"Quét trực tiếp · {(it.get('source') or 'Sàn').strip()}",
                    "page_url": (it.get("page_url") or "").strip(),
                    "image_url": _img_to_data_url(im, max_side=200),
                    "raw_image_url": (it.get("image_url") or "").strip(),
                    "nampm_prob": round(p_cal, 4),
                    "nampm_neural_prob": round(float(p_nam[idx]), 4),
                    "naive_prob": round(float(p_naive[idx]), 4),
                    "is_match": is_exact,
                    "is_exact_match": is_exact,
                    "match_tier": match_tier,
                    "g_img": round(float(g_img[idx]), 4),
                    "g_txt": round(float(g_txt[idx]), 4),
                    "g_cross": round(float(g_cross[idx]), 4),
                    "cos_img": round(cos_i_val, 4),
                    "cos_txt": round(cos_t_val, 4),
                    "ce_prob": round(ce_p, 4),
                    "uncertainty": round(float(unc_arr[idx]), 4),
                    "ood_score": round(target_ood, 4),
                    "pair_token": ptok,
                    "sku_audit": {
                        "has_conflict": aud["has_conflict"],
                        "conflicts": aud["conflicts"],
                        "matches": aud["matches"],
                        "matched_variant": aud.get("matched_variant"),
                    },
                }
            )

        scored.sort(key=lambda r: -(
            (1.0 if r["match_tier"] == "exact" else (0.45 if r["match_tier"] == "similar" else 0.0))
            + r["nampm_prob"]
            + 0.12 * (r["g_img"] * r["cos_img"] + r["g_txt"] * r["cos_txt"])
        ))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        harvest_res = None
        if also_save_to_catalog:
            batch_out = self.add_clips_batch(raw_items[:30], auto_harvest=True)
            harvest_res = batch_out.get("harvest_detail")

        auto_retrain_started = self.maybe_trigger_auto_retrain() if save_to_lake else False
        if save_to_lake and (lake_items_added > 0 or lake_pairs_added > 0):
            self.cloud_sync.schedule_sync(reason="scan_live_page")
        lake_stats_now = self.lake.get_stats()

        result = {
            "target": {
                "id": target["id"],
                "title": target_title,
                "price": target.get("price", ""),
                "price_num": parse_price_vnd(target.get("price", "")),
                "source": target.get("source", ""),
                "image_url": target["image_url"],
                "variants": target_variants,
            },
            "total_scanned": len(scored),
            "matched_count": sum(1 for r in scored if r["is_match"]),
            "exact_count": sum(1 for r in scored if r["match_tier"] == "exact"),
            "similar_count": sum(1 for r in scored if r["match_tier"] == "similar"),
            "conflict_count": sum(1 for r in scored if r["match_tier"] == "conflict"),
            "threshold": round(self.nampm_th, 3),
            "naive_threshold": round(self.naive_th, 3),
            "elapsed_ms": elapsed_ms,
            "harvest_detail": harvest_res,
            "lake_ingested": {
                "enabled": bool(save_to_lake),
                "items_added": lake_items_added,
                "pairs_added": lake_pairs_added,
                "lake_total": lake_stats_now.get("lake_items", 0),
                "pairs_total": lake_stats_now.get("total_new_pairs", 0),
                "auto_retrain_triggered": auto_retrain_started,
                "model_version": self.model_version,
            },
            "results": scored,
        }
        self.last_scan = result
        return result

    def build_pair_blob_from_titles(self, title_a: str, title_b: str) -> bytes:
        blank = make_missing_image((224, 224))
        e_i1, e_t1, q_i1, q_t1 = self.encode_single(blank, title_a)
        e_i2, e_t2, q_i2, q_t2 = self.encode_single(blank, title_b)
        ce = self.reranker.score_one(title_a, title_b, symmetric=True)
        return pack_pair_feature_dict(e_i1, e_i2, e_t1, e_t2, q_i1, q_i2, q_t1, q_t2, _pack_cf(ce))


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


app = FastAPI(title="NAM-PM v2 Workbench", version="2.5", lifespan=_lifespan)
# Scoped CORS: allows local Workbench, Chrome/Edge extensions, Shopee/Lazada/Tiki overlays, HF Spaces & team tunnels
# while blocking arbitrary untrusted third-party websites from forging cross-origin mutating requests.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=(
        r"^(https?://(127\.0\.0\.1|localhost)(:\d+)?|"
        r"(chrome|moz)-extension://[a-z0-9-]+|"
        r"https://([a-z0-9-]+\.)?(shopee\.vn|lazada\.vn|tiki\.vn|hf\.space|huggingface\.co|trycloudflare\.com|ngrok-free\.app))$"
    ),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Accept"],
)


# Optional team API key guard (activated when NAMPM_API_KEY env var is set) + Sliding-Window Rate Limiter + Security Headers
_PROTECTED_MUTATING_PREFIXES = ("/api/learning/", "/api/feedback", "/api/clips")
_HEAVY_MUTATING_PATHS = ("/api/learning/update", "/api/learning/auto-cycle", "/api/learning/import-bundle", "/api/learning/rollback")
_RATE_BUCKETS: Dict[str, deque] = {}
_RATE_LOCK = threading.Lock()


@app.middleware("http")
async def _security_and_rate_guard(request: Request, call_next):
    path = request.url.path
    method = request.method.upper()

    # 1. Optional team shared API Key on mutating routes (activated whenever NAMPM_API_KEY is configured)
    required_key = os.environ.get("NAMPM_API_KEY", "").strip()
    if required_key and method in ("POST", "DELETE", "PUT", "PATCH"):
        if any(path.startswith(p) for p in _PROTECTED_MUTATING_PREFIXES):
            provided = (request.headers.get("x-api-key") or request.query_params.get("api_key") or "").strip()
            if provided != required_key:
                return JSONResponse(
                    {"detail": "Thiếu hoặc sai X-API-Key (server đang bật chế độ bảo vệ NAMPM_API_KEY)."},
                    status_code=401,
                )

    # 2. Lightweight per-IP sliding-window rate limiter for remote public traffic (never throttles localhost/tests)
    rl_enabled = os.environ.get("NAMPM_RATE_LIMIT_ENABLED", "1").strip().lower() not in ("0", "false", "off")
    client_host = (request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else ""))
    is_local_client = client_host in ("", "127.0.0.1", "::1", "localhost", "testclient")
    if rl_enabled and (not is_local_client) and method in ("POST", "DELETE", "PUT", "PATCH"):
        is_heavy = any(path.startswith(hp) for hp in _HEAVY_MUTATING_PATHS)
        limit = 20 if is_heavy else 120
        bucket_key = f"{client_host}:{'heavy' if is_heavy else 'write'}"
        now_ts = time.monotonic()
        with _RATE_LOCK:
            dq = _RATE_BUCKETS.setdefault(bucket_key, deque())
            while dq and (now_ts - dq[0]) > 60.0:
                dq.popleft()
            if len(dq) >= limit:
                return JSONResponse(
                    {"detail": "Quá nhiều yêu cầu trong 1 phút. Vui lòng chờ giây lát rồi thử lại."},
                    status_code=429,
                )
            dq.append(now_ts)

    response = await call_next(request)
    # 3. Standard security headers (HF Spaces iframe-compatible!)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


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


def _request_origin(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if host:
        return f"{proto}://{host}".rstrip("/")
    return str(request.base_url).rstrip("/")


@app.get("/api/health")
def api_health():
    eng = get_engine()
    lake_stats = eng.lake.get_stats()
    return {
        "status": "ready",
        "shared_ready": True,
        "device": eng.device,
        "multilingual": eng.multilingual_active,
        "use_v2": eng.use_v2,
        "model_version": eng.model_version,
        "temperature": round(eng.temperature, 4),
        "cross_encoder_active": eng.reranker.available,
        "ocr_active": eng.ocr.available,
        "catalog_size": len(eng.catalog_items),
        "clips_count": len(eng.clips),
        "lake_stats": lake_stats,
        "cloud_sync": eng.cloud_sync.get_status(),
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
        raw = await _read_upload_limited(file, MAX_IMAGE_UPLOAD_BYTES, "Ảnh tìm kiếm")
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="File ảnh tải lên không hợp lệ hoặc bị hỏng.")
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
            raw_im = await _read_upload_limited(file_obj, MAX_IMAGE_UPLOAD_BYTES, "Ảnh so sánh")
            try:
                im = Image.open(io.BytesIO(raw_im)).convert("RGB")
            except Exception:
                raise HTTPException(status_code=400, detail="File ảnh so sánh không hợp lệ hoặc bị hỏng.")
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
    slot: Optional[str] = "search"
    add_to_catalog: bool = True


@app.post("/api/clips")
def api_ingest_clip(payload: ClipIngestPayload, request: Request):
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
    eng.cloud_sync.schedule_sync(reason="add_clip")

    resp: Dict[str, Any] = {
        "clip": clip,
        "active_pair": eng.active_pair,
        "active_target": eng.active_target,
        "lake_stats": eng.lake.get_stats(),
        "workbench_url": f"{_request_origin(request)}/?clip={clip['id']}&slot={payload.slot}",
    }
    if payload.slot == "search":
        search_res = eng.search_catalog(
            query_img=img,
            query_title=clip["title"],
            top_k=12,
            exclude_id=clip["id"],
            query_variants=clip.get("variants") or None,
        )
        resp["quick_matches"] = search_res["results"][:10]
        resp["telemetry"] = search_res["telemetry"]
    return resp


class ScanPagePayload(BaseModel):
    target_id: Optional[str] = None
    items: List[Dict[str, Any]]
    save_to_catalog: bool = True
    save_to_lake: bool = True


@app.get("/api/target")
def api_get_target():
    eng = get_engine()
    return {"target": eng.active_target}


@app.post("/api/scan-page")
def api_scan_live_page(payload: ScanPagePayload, request: Request):
    eng = get_engine()
    target = eng.active_target
    if payload.target_id:
        found = next((c for c in eng.clips if c["id"] == payload.target_id), None)
        if found:
            target = found
            eng.active_target = found
    if target is None:
        raise HTTPException(status_code=400, detail="Chưa có sản phẩm mẫu đang tìm. Hãy mở 1 trang sản phẩm và bấm Tìm tương tự trước.")
    res = eng.scan_live_page(
        target,
        payload.items,
        also_save_to_catalog=payload.save_to_catalog,
        save_to_lake=payload.save_to_lake,
    )
    res["workbench_url"] = f"{_request_origin(request)}/?mode=live_scan"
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
    eng = get_engine()
    records = build_realistic_benchmark_batch(eng, num_products=max(4, min(25, num_products)), noisy_mode=noisy_mode, seed=seed)
    res = run_multimodal_clustering(eng, records, threshold_override=threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    return res


class ClusterTextPayload(BaseModel):
    items: List[Dict[str, Any]]
    threshold: Optional[float] = None
    save_to_lake: bool = True


@app.post("/api/cluster/clips")
def api_cluster_clips(
    threshold: Optional[float] = Form(None),
    clip_ids: Optional[str] = Form(None),
):
    eng = get_engine()
    if not eng.clips:
        raise HTTPException(status_code=400, detail="Chưa có sản phẩm nào được bắt từ trình duyệt để gom cụm.")
    selected_set = None
    if clip_ids:
        parsed_ids = [x.strip() for x in clip_ids.split(",") if x.strip()]
        if parsed_ids:
            selected_set = set(parsed_ids)

    source_clips = [c for c in eng.clips if (selected_set is None or c["id"] in selected_set)]
    if len(source_clips) < 2:
        raise HTTPException(status_code=400, detail="Cần chọn ít nhất 2 sản phẩm để hệ thống so sánh và gom cụm.")

    records = []
    for c in source_clips[:150]:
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


@app.post("/api/cluster/text")
def api_cluster_text(payload: ClusterTextPayload):
    """Cluster a quick pasted list of product lines (title | price | source) without needing a CSV file."""
    eng = get_engine()
    raw_items = payload.items or []
    records = []
    placeholder_img = make_missing_image((224, 224))
    placeholder_url = _img_to_data_url(placeholder_img, max_side=120)

    for idx, item in enumerate(raw_items[:120]):
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        p_raw = str(item.get("price") or "").strip()
        src = str(item.get("source") or "Nhập tay").strip() or "Nhập tay"
        page_url = str(item.get("page_url") or "").strip()
        records.append(
            {
                "id": f"txt_{idx + 1}",
                "gt_cluster": None,
                "title": title,
                "pil_img": placeholder_img,
                "image_url": placeholder_url,
                "price_num": parse_price_vnd(p_raw),
                "price_raw": p_raw,
                "source": src,
                "page_url": page_url,
                "variants": [],
                "noise_tag": "Chỉ có tiêu đề",
            }
        )
    if len(records) < 2:
        raise HTTPException(status_code=400, detail="Cần nhập ít nhất 2 dòng sản phẩm để gom cụm.")
    res = run_multimodal_clustering(eng, records, threshold_override=payload.threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    if payload.save_to_lake:
        batch_out = eng.add_clips_batch(deduped[:35], auto_harvest=True, save_to_inbox=False)
        auto_started = eng.maybe_trigger_auto_retrain()
        if batch_out.get("added", 0) > 0 or batch_out.get("harvested", 0) > 0:
            eng.cloud_sync.schedule_sync(reason="cluster_live_items")
        st = eng.lake.get_stats()
        res["lake_ingested"] = {
            "enabled": True,
            "items_added": int(batch_out.get("added", 0)),
            "pairs_added": int(batch_out.get("harvested", 0)),
            "lake_total": st.get("lake_items", 0),
            "pairs_total": st.get("total_new_pairs", 0),
            "auto_retrain_triggered": auto_started,
            "model_version": eng.model_version,
        }
    return res


@app.post("/api/cluster/live-items")
def api_cluster_live_items(payload: ClusterTextPayload):
    """Directly cluster all visible product cards scraped from the active Shopee/Lazada screen."""
    eng = get_engine()
    raw_items = payload.items or []
    deduped, seen = [], set()
    for it in raw_items[:65]:
        title = str(it.get("title") or "").strip()
        url = str(it.get("page_url") or "").strip()
        if not title:
            continue
        k = (title.lower()[:45], url)
        if k in seen:
            continue
        seen.add(k)
        deduped.append(it)

    if len(deduped) < 2:
        raise HTTPException(status_code=400, detail="Cần ít nhất 2 sản phẩm hiển thị trên màn hình để gom nhóm.")

    def _load(it: Dict[str, Any]):
        im = _decode_data_url_or_fetch(it.get("image_data"), it.get("image_url"))
        if im is None:
            im = make_missing_image((224, 224))
        return it, im

    loaded = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for pair in pool.map(_load, deduped):
            loaded.append(pair)

    records = []
    for idx, (it, im) in enumerate(loaded):
        title = str(it.get("title") or "").strip()
        p_raw = str(it.get("price") or "").strip()
        raw_img_url = str(it.get("image_url") or "").strip()
        records.append(
            {
                "id": f"scr_{idx + 1}",
                "gt_cluster": None,
                "title": title,
                "pil_img": im,
                "image_url": raw_img_url if raw_img_url.startswith("http") else _img_to_data_url(im, max_side=160),
                "price_num": parse_price_vnd(p_raw),
                "price_raw": p_raw,
                "source": str(it.get("source") or "Shopee").strip(),
                "page_url": str(it.get("page_url") or "").strip(),
                "variants": it.get("variants") or [],
                "noise_tag": "Sạch",
            }
        )

    res = run_multimodal_clustering(eng, records, threshold_override=payload.threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])
    if payload.save_to_lake:
        batch_out = eng.add_clips_batch(deduped[:35], auto_harvest=True, save_to_inbox=False)
        auto_started = eng.maybe_trigger_auto_retrain()
        if batch_out.get("added", 0) > 0 or batch_out.get("harvested", 0) > 0:
            eng.cloud_sync.schedule_sync(reason="cluster_live_items")
        st = eng.lake.get_stats()
        res["lake_ingested"] = {
            "enabled": True,
            "items_added": int(batch_out.get("added", 0)),
            "pairs_added": int(batch_out.get("harvested", 0)),
            "lake_total": st.get("lake_items", 0),
            "pairs_total": st.get("total_new_pairs", 0),
            "auto_retrain_triggered": auto_started,
            "model_version": eng.model_version,
        }
    return res


@app.post("/api/cluster/upload")
async def api_cluster_upload(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
    ingest_to_lake: bool = Form(True),
):
    eng = get_engine()
    raw = await _read_upload_limited(file, MAX_TABLE_UPLOAD_BYTES, "Bảng CSV/Excel")
    try:
        records = parse_uploaded_table(raw, file.filename or "upload.csv", eng, max_rows=150)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if len(records) < 2:
        raise HTTPException(status_code=400, detail="Cần ít nhất 2 dòng sản phẩm hợp lệ trong file để gom cụm.")
    res = run_multimodal_clustering(eng, records, threshold_override=threshold)
    eng.last_cluster_export = res.pop("rows_for_export", [])

    # Also ingest newly uploaded records into Live Data Lake so CSV uploads grow system knowledge!
    if ingest_to_lake:
        lake_items = []
        for r in records[:80]:
            e_i, e_t, q_i, q_t = eng.encode_single(r["pil_img"], r["title"])
            ood = compute_ood_score(e_i, e_t, eng.proto_img, eng.proto_txt)
            eng.lake.ingest_item(
                item_id=f"csv_{uuid.uuid4().hex[:8]}",
                title=r["title"],
                e_img=e_i, e_txt=e_t, q_img=q_i, q_txt=q_t,
                price=r.get("price_raw", ""),
                source=r.get("source", "CSV Upload"),
                page_url=_sanitize_http_url(r.get("page_url", "")),
                category="live_ingested",
                variants=r.get("variants") or [],
                ood_score=ood,
            )
            lake_items.append({"title": r["title"], "e_img": e_i, "e_txt": e_t, "q_img": q_i, "q_txt": q_t})
        if len(lake_items) >= 2:
            res["harvest_detail"] = eng.lake.harvest_weak_pairs(lake_items, eng.reranker, domain="csv_upload", max_pairs=40)
        if lake_items:
            eng.cloud_sync.schedule_sync(reason="cluster_csv_upload")
    return res


@app.get("/api/cluster/sample-csv")
def api_cluster_sample_csv():
    eng = get_engine()
    data = build_sample_csv_bytes(eng)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mau_gom_cum_nhieu_san_nhom14.csv"'},
    )


@app.get("/api/cluster/export-csv")
def api_cluster_export_csv():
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
    passive_lake_only: bool = False


@app.post("/api/clips/batch")
def api_ingest_clips_batch(payload: BatchClipPayload):
    eng = get_engine()
    out = eng.add_clips_batch(
        payload.items,
        auto_harvest=True,
        save_to_inbox=not payload.passive_lake_only,
    )
    out["auto_retrain_triggered"] = eng.maybe_trigger_auto_retrain()
    if out.get("added", 0) > 0 or out.get("harvested", 0) > 0:
        eng.cloud_sync.schedule_sync(reason="batch_ingest")
    return out


@app.get("/api/clips")
def api_list_clips():
    eng = get_engine()
    return {"clips": eng.clips, "active_pair": eng.active_pair, "lake_stats": eng.lake.get_stats()}


@app.delete("/api/clips/{clip_id}")
def api_delete_clip(clip_id: str):
    eng = get_engine()
    with eng._catalog_lock:
        before = len(eng.clips)
        eng.clips = [c for c in eng.clips if c["id"] != clip_id]
        if len(eng.clips) == before:
            raise HTTPException(status_code=404, detail="Không tìm thấy mục cần xóa")
        eng._save_clips()
        for s in ("A", "B"):
            if eng.active_pair.get(s) == clip_id:
                eng.active_pair[s] = None
        remaining = len(eng.clips)
    return {"deleted": clip_id, "remaining": remaining}


# ==============================================================================
# PART 5: ACTIVE LEARNING & CONTINUAL LEARNING ROUTES
# ==============================================================================

class FeedbackPayload(BaseModel):
    label: int  # 1 = same physical product, 0 = different product
    queue_id: Optional[str] = None
    pair_token: Optional[str] = None
    title_a: Optional[str] = ""
    title_b: Optional[str] = ""
    domain: Optional[str] = "live"
    note: Optional[str] = ""


@app.post("/api/feedback")
def api_submit_feedback(payload: FeedbackPayload):
    """Human-in-the-Loop feedback endpoint for Active & Continual Learning."""
    eng = get_engine()
    if payload.queue_id:
        try:
            res = eng.lake.submit_feedback(
                title_a=payload.title_a or "",
                title_b=payload.title_b or "",
                label=payload.label,
                queue_id=payload.queue_id,
                note=payload.note or "Xác nhận từ hàng đợi Active Learning",
            )
            auto_started = eng.maybe_trigger_auto_retrain()
            eng.cloud_sync.schedule_sync(reason="feedback_queue")
            return {**res, "lake_stats": eng.lake.get_stats(), "auto_retrain_triggered": auto_started}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    if payload.pair_token and payload.pair_token in eng.pair_cache:
        cached = eng.pair_cache[payload.pair_token]
        res = eng.lake.submit_feedback(
            title_a=cached["title_a"],
            title_b=cached["title_b"],
            label=payload.label,
            feat_blob=cached["feat_blob"],
            ocr_a=cached["ocr_a"],
            ocr_b=cached["ocr_b"],
            domain=cached["domain"],
            note=payload.note or "Phản hồi trực tiếp từ Workbench",
        )
        auto_started = eng.maybe_trigger_auto_retrain()
        eng.cloud_sync.schedule_sync(reason="feedback_pair")
        return {**res, "lake_stats": eng.lake.get_stats(), "auto_retrain_triggered": auto_started}

    ta = (payload.title_a or "").strip()
    tb = (payload.title_b or "").strip()
    if not ta or not tb:
        raise HTTPException(status_code=400, detail="Cần cung cấp queue_id, pair_token hoặc cả title_a và title_b.")
    blob = eng.build_pair_blob_from_titles(ta, tb)
    res = eng.lake.submit_feedback(
        title_a=ta,
        title_b=tb,
        label=payload.label,
        feat_blob=blob,
        domain=payload.domain or "manual",
        note=payload.note or "Phản hồi thủ công",
    )
    auto_started = eng.maybe_trigger_auto_retrain()
    eng.cloud_sync.schedule_sync(reason="feedback")
    return {**res, "lake_stats": eng.lake.get_stats(), "auto_retrain_triggered": auto_started}


@app.get("/api/learning/status")
def api_learning_status():
    eng = get_engine()
    st = eng.lake.get_stats()
    delta_done = max(0, int(st.get("total_new_pairs", 0)) - eng._last_auto_train_pairs)
    l_img, l_txt = eng.lake.get_learned_prototypes()
    learned_brands = eng.lake.discover_emerging_brands()
    return {
        "use_v2": eng.use_v2,
        "model_version": eng.model_version,
        "temperature": round(eng.temperature, 4),
        "threshold": round(eng.nampm_th, 3),
        "replay_buffer_ready": REPLAY_BUFFER_PATH.exists(),
        "auto_train_enabled": eng.auto_train_enabled,
        "auto_train_delta_pairs": eng.auto_train_delta_pairs,
        "auto_train_in_progress": eng._train_lock.locked(),
        "pairs_since_last_auto_train": delta_done,
        "consecutive_pseudo_promotes": eng._consecutive_pseudo_promotes,
        "learned_brands_count": len(learned_brands),
        "learned_brands_sample": sorted(learned_brands)[:20],
        "learned_prototypes_count": int(len(l_txt)) if l_txt is not None else 0,
        "api_key_protected": bool(os.environ.get("NAMPM_API_KEY", "").strip()),
        "cloud_sync": eng.cloud_sync.get_status(),
        "stats": st,
        "versions": eng.lake.list_versions(limit=15),
    }


@app.get("/api/learning/pairs")
def api_learning_pairs(limit: int = 80):
    eng = get_engine()
    return {
        "pairs": eng.lake.list_labeled_pairs(limit=max(1, min(500, limit))),
        "stats": eng.lake.get_stats(),
    }


class AutoTrainConfigPayload(BaseModel):
    enabled: bool = True
    delta_pairs: int = 8


@app.post("/api/learning/auto-config")
def api_learning_auto_config(payload: AutoTrainConfigPayload):
    eng = get_engine()
    eng.auto_train_enabled = bool(payload.enabled)
    eng.auto_train_delta_pairs = max(4, min(60, int(payload.delta_pairs)))
    triggered = eng.maybe_trigger_auto_retrain() if eng.auto_train_enabled else False
    return {
        "auto_train_enabled": eng.auto_train_enabled,
        "auto_train_delta_pairs": eng.auto_train_delta_pairs,
        "auto_retrain_triggered": triggered,
    }


@app.post("/api/learning/auto-cycle")
def api_learning_auto_cycle():
    """Run one complete self-learning iteration: auto-harvest pairs from Live Lake -> train + Replay + Regression Gate."""
    eng = get_engine()
    if not eng.use_v2:
        raise HTTPException(status_code=400, detail="Cần mô hình NAM-PM v2 để chạy tự học.")
    if not REPLAY_BUFFER_PATH.exists():
        raise HTTPException(status_code=400, detail="Chưa có bộ đệm hồi tưởng T0 (checkpoints/t0_replay_buffer.npz).")

    items = eng.lake.list_items(limit=400)
    harvest = eng.lake.harvest_weak_pairs(items, eng.reranker, domain="auto_cycle", max_pairs=80)
    with eng._train_lock:
        shadow_model = copy.deepcopy(eng.nampm_model).to(eng.device)
        upd = eng.lake.run_incremental_update(
            model=shadow_model,
            scalers=eng.scalers,
            replay_buffer_path=REPLAY_BUFFER_PATH,
            device=eng.device,
            epochs=12,
            lr=5e-4,
            min_new_pairs=4,
        )
        if upd.get("updated"):
            eng._promote_shadow_model(shadow_model, upd["version_id"])
            eng._consecutive_pseudo_promotes = 0
        st = eng.lake.get_stats()
        eng._last_auto_train_pairs = int(st.get("total_new_pairs", 0))
        eng._last_human_pairs_trained = int(st.get("human_feedback_pairs", 0))
    eng.cloud_sync.schedule_sync(reason="auto_cycle", immediate=bool(upd.get("updated")))
    return {
        "harvest": harvest,
        **upd,
        "stats": st,
        "model_version": eng.model_version,
    }


@app.get("/api/learning/export-pairs")
def api_learning_export_pairs():
    eng = get_engine()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = eng.lake.export_pairs_csv_bytes()
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="tap_huan_luyen_cap_NAM_PM_{ts}.csv"'},
    )


@app.get("/api/learning/export-items")
def api_learning_export_items():
    eng = get_engine()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = eng.lake.export_items_csv_bytes()
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="kho_san_pham_live_lake_{ts}.csv"'},
    )


@app.get("/api/learning/export-bundle")
def api_learning_export_bundle():
    eng = get_engine()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    data = eng.lake.export_full_bundle_zip_bytes(model_version=eng.model_version)
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="goi_tap_huan_luyen_tu_hoc_NAM_PM_{ts}.zip"'},
    )


@app.post("/api/learning/import-bundle")
async def api_learning_import_bundle(
    file: UploadFile = File(...),
    auto_train: bool = Form(True),
):
    """Import & merge another teammate's self-learning bundle (.zip / .db / .csv) with zero data loss and optional auto-retrain."""
    eng = get_engine()
    raw = await _read_upload_limited(file, MAX_BUNDLE_UPLOAD_BYTES, "Gói dữ liệu đồng bộ")
    fname = (file.filename or "").lower()
    if not raw:
        raise HTTPException(status_code=400, detail="File tải lên đang rỗng.")

    merge_res: Dict[str, Any] = {}
    if fname.endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = zf.namelist()
                db_name = next((n for n in names if n.endswith(".db") and ".." not in n), None)
                csv_pair_name = next((n for n in names if "cap" in n.lower() and n.endswith(".csv") and ".." not in n), None)
                if db_name:
                    try:
                        merge_res = eng.lake.merge_from_sqlite_bytes(_safe_zip_read(zf, db_name))
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=str(exc))
                elif csv_pair_name:
                    raw = _safe_zip_read(zf, csv_pair_name, MAX_TABLE_UPLOAD_BYTES)
                    fname = csv_pair_name.lower()
                else:
                    raise HTTPException(status_code=400, detail="File .zip không chứa gói đồng bộ Live Lake (.db hoặc CSV cặp huấn luyện).")
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="File .zip bị hỏng hoặc không đúng định dạng.")

    if not merge_res and fname.endswith(".db"):
        try:
            merge_res = eng.lake.merge_from_sqlite_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if not merge_res and fname.endswith(".csv"):
        text = raw.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        added_p = skipped_p = 0
        for row in reader:
            ta = (row.get("San_pham_A") or row.get("title_a") or "").strip()
            tb = (row.get("San_pham_B") or row.get("title_b") or "").strip()
            lbl_raw = row.get("Nhan_y") if row.get("Nhan_y") is not None else row.get("label")
            if not ta or not tb or lbl_raw is None or str(lbl_raw).strip() == "":
                skipped_p += 1
                continue
            try:
                lbl = 1 if int(float(str(lbl_raw).strip())) > 0 else 0
            except ValueError:
                skipped_p += 1
                continue
            src_txt = str(row.get("Nguon_du_lieu") or row.get("source") or "")
            src_key = "human_feedback" if ("người" in src_txt.lower() or "human" in src_txt.lower()) else "teacher_pseudo"
            blob = eng.build_pair_blob_from_titles(ta, tb)
            eng.lake.submit_feedback(
                title_a=ta,
                title_b=tb,
                label=lbl,
                feat_blob=blob,
                ocr_a=(row.get("OCR_A") or "").strip(),
                ocr_b=(row.get("OCR_B") or "").strip(),
                domain=(row.get("Mien_du_lieu") or "imported_csv").strip(),
                note=(row.get("Ghi_chu") or f"Nhập từ {file.filename}").strip(),
                source=src_key,
                confidence=float(row.get("Do_tin_cay") or 0.9),
                weight=2.0 if src_key == "human_feedback" else 1.0,
            )
            added_p += 1
        merge_res = {
            "mode": "csv_pairs_import",
            "items_added": 0,
            "items_skipped": 0,
            "pairs_added": added_p,
            "pairs_updated": 0,
            "pairs_skipped": skipped_p,
            "queue_added": 0,
        }

    if not merge_res:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file .zip (gói tự học), .db (lake.db) hoặc .csv (tập cặp huấn luyện).")

    # Sync newly merged lake items into live in-memory vector catalog too!
    eng._index_lake_only_items()

    train_res: Optional[Dict[str, Any]] = None
    st_before_train = eng.lake.get_stats()
    if auto_train and eng.use_v2 and REPLAY_BUFFER_PATH.exists() and st_before_train.get("total_new_pairs", 0) >= 4:
        with eng._train_lock:
            shadow_model = copy.deepcopy(eng.nampm_model).to(eng.device)
            train_res = eng.lake.run_incremental_update(
                model=shadow_model,
                scalers=eng.scalers,
                replay_buffer_path=REPLAY_BUFFER_PATH,
                device=eng.device,
                epochs=12,
                lr=5e-4,
                min_new_pairs=4,
            )
            if train_res.get("updated"):
                eng._promote_shadow_model(shadow_model, train_res["version_id"])
                eng._consecutive_pseudo_promotes = 0
            st_after = eng.lake.get_stats()
            eng._last_auto_train_pairs = int(st_after.get("total_new_pairs", 0))
            eng._last_human_pairs_trained = int(st_after.get("human_feedback_pairs", 0))

    eng.cloud_sync.schedule_sync(reason="import_bundle", immediate=True)
    return {
        "filename": file.filename,
        "merge": merge_res,
        "train": train_res,
        "stats": eng.lake.get_stats(),
        "model_version": eng.model_version,
        "catalog_size": len(eng.catalog_items),
    }


@app.get("/api/learning/queue")
def api_learning_queue(limit: int = 20):
    eng = get_engine()
    return {"queue": eng.lake.get_active_learning_queue(limit=max(1, min(50, limit)))}


@app.post("/api/learning/queue/{queue_id}/dismiss")
def api_learning_dismiss(queue_id: str):
    eng = get_engine()
    with eng.lake._connect() as conn:
        conn.execute("UPDATE uncertain_queue SET status = 'dismissed' WHERE queue_id = ?", (queue_id,))
    return {"dismissed": queue_id, "stats": eng.lake.get_stats()}


class HarvestRequestPayload(BaseModel):
    domain: str = "live_lake"
    max_pairs: int = 60
    titles: Optional[List[str]] = None


@app.post("/api/learning/harvest")
def api_learning_harvest(payload: HarvestRequestPayload):
    """Autonomously harvest high-confidence positive & hard-negative pairs from new Live Data Lake items."""
    eng = get_engine()
    if payload.titles:
        items = []
        blank = make_missing_image((224, 224))
        for raw_t in payload.titles[:80]:
            t = str(raw_t or "").strip()
            if not t:
                continue
            e_i, e_t, q_i, q_t = eng.encode_single(blank, t)
            ood = compute_ood_score(e_i, e_t, eng.proto_img, eng.proto_txt)
            eng.lake.ingest_item(
                item_id=f"seed_{uuid.uuid4().hex[:8]}",
                title=t, e_img=e_i, e_txt=e_t, q_img=q_i, q_txt=q_t,
                source="API Seed", category="live_ingested", ood_score=ood,
            )
            items.append({"title": t, "e_img": e_i, "e_txt": e_t, "q_img": q_i, "q_txt": q_t})
    else:
        items = eng.lake.list_items(limit=300)

    res = eng.lake.harvest_weak_pairs(items, eng.reranker, domain=payload.domain, max_pairs=max(4, min(120, payload.max_pairs)))
    if res.get("harvested_total", 0) > 0 or res.get("queued_uncertain", 0) > 0:
        eng.cloud_sync.schedule_sync(reason="harvest")
    return {**res, "stats": eng.lake.get_stats()}


class ContinualUpdatePayload(BaseModel):
    epochs: int = 12
    lr: float = 5e-4
    min_new_pairs: int = 4


@app.post("/api/learning/update")
def api_learning_update(payload: ContinualUpdatePayload):
    """Run Continual Incremental Learning (T_new + T0 Replay + Diagonal EWC + Holdout Gate) with shadow-model atomic swap!"""
    eng = get_engine()
    if not eng.use_v2:
        raise HTTPException(status_code=400, detail="Cần mô hình NAM-PM v2 để chạy học liên tục.")
    if not REPLAY_BUFFER_PATH.exists():
        raise HTTPException(status_code=400, detail="Chưa có bộ đệm hồi tưởng T0 (checkpoints/t0_replay_buffer.npz).")

    with eng._train_lock:
        shadow_model = copy.deepcopy(eng.nampm_model).to(eng.device)
        res = eng.lake.run_incremental_update(
            model=shadow_model,
            scalers=eng.scalers,
            replay_buffer_path=REPLAY_BUFFER_PATH,
            device=eng.device,
            epochs=max(4, min(25, payload.epochs)),
            lr=payload.lr,
            min_new_pairs=max(2, payload.min_new_pairs),
        )
        if res.get("updated"):
            eng._promote_shadow_model(shadow_model, res["version_id"])
            eng._consecutive_pseudo_promotes = 0
        st = eng.lake.get_stats()
        eng._last_auto_train_pairs = int(st.get("total_new_pairs", 0))
        eng._last_human_pairs_trained = int(st.get("human_feedback_pairs", 0))
    res["stats"] = st
    res["model_version"] = eng.model_version
    eng.cloud_sync.schedule_sync(reason="manual_update", immediate=bool(res.get("updated")))
    return res


class RollbackPayload(BaseModel):
    version_id: str


@app.post("/api/learning/rollback")
def api_learning_rollback(payload: RollbackPayload):
    eng = get_engine()
    if not eng.use_v2:
        raise HTTPException(status_code=400, detail="Cần mô hình NAM-PM v2.")
    with eng._train_lock:
        if payload.version_id == "base":
            ck = torch.load(V2_BASE_CKPT, map_location=eng.device, weights_only=False)
            fresh = copy.deepcopy(eng.nampm_model).to(eng.device)
            fresh.load_state_dict(ck["state_dict"])
            fresh.eval()
            eng.nampm_model = fresh
            eng.model_version = "M8_NAM_PM_v2"
            eng.temperature = float(fresh.temperature.item())
            eng._consecutive_pseudo_promotes = 0
            if V2_LIVE_CKPT.exists():
                V2_LIVE_CKPT.unlink()
            eng.cloud_sync.schedule_sync(reason="rollback_base", immediate=True)
            return {"rolled_back_to": "M8_NAM_PM_v2", "temperature": round(eng.temperature, 4)}
        try:
            fresh = copy.deepcopy(eng.nampm_model).to(eng.device)
            out = eng.lake.rollback_version(fresh, payload.version_id, device=eng.device)
            eng.nampm_model = fresh
            eng.model_version = payload.version_id
            eng.temperature = float(fresh.temperature.item())
            eng.cloud_sync.schedule_sync(reason=f"rollback_{payload.version_id}", immediate=True)
            return out
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/learning/versions")
def api_learning_versions():
    eng = get_engine()
    return {"current_version": eng.model_version, "versions": eng.lake.list_versions(limit=20)}


def main() -> None:
    import uvicorn
    host = os.environ.get("NAMPM_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("NAMPM_PORT", "8000")))
    uvicorn.run("src.web_app:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
