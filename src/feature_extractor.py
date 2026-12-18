"""GPU Feature Extraction with CLIP ViT-B/32 on Clean & Real-Corrupted E-Commerce Views.

Encodes real PIL images and real product titles (both clean and genuinely corrupted via
src.noise_engine) using a frozen pretrained CLIP encoder on CUDA, and saves compact
float16/float32 numpy caches so all baselines, proposed models, and noise stress-tests run
fast and reproducibly on 100% authentic pixel/text corruptions.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from src.config import CACHE_DIR, CLIP_MODEL_NAME, DATA_DIR, SEED
from src.noise_engine import (
    compute_image_quality_cues,
    compute_text_quality_cues,
    corrupt_image,
    corrupt_text,
    make_missing_image,
)


class CLIPFeatureExtractor:
    """Wrapper around Hugging Face CLIP ViT-B/32 for fast batched GPU extraction."""

    def __init__(self, model_name: str = CLIP_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[FeatureExtractor] Loading {model_name} on {self.device}...")
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image], batch_size: int = 128) -> np.ndarray:
        feats = []
        use_amp = self.device.startswith("cuda")
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb = self.model.get_image_features(pixel_values=pixel_values)
                if not isinstance(emb, torch.Tensor):
                    emb = emb.pooler_output
                emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
            feats.append(emb.float().cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 256) -> np.ndarray:
        feats = []
        use_amp = self.device.startswith("cuda")
        for i in range(0, len(texts), batch_size):
            batch = [t if (t and t.strip()) else " " for t in texts[i : i + batch_size]]
            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb = self.model.get_text_features(**inputs)
                if not isinstance(emb, torch.Tensor):
                    emb = emb.pooler_output
                emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-8)
            feats.append(emb.float().cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def _extract_image_bank(
    extractor: CLIPFeatureExtractor,
    keys: List[Tuple[str, str]],
    img_map: dict,
    modes: List[str],
    seed: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """For a list of unique (item_id, image_id) keys, extract embeddings & quality cues
    under each requested corruption mode ('clean', 'mixed', 'blur', 'banner', 'occlusion', 'missing').
    """
    results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mode_idx, mode in enumerate(modes):
        rng = random.Random(seed + 1009 * (mode_idx + 1))
        if mode == "missing":
            # All missing images share the exact same gray placeholder embedding & cue
            blank = make_missing_image((224, 224))
            emb_single = extractor.encode_images([blank], batch_size=1)[0]
            cue_single = compute_image_quality_cues(blank)
            embs = np.repeat(emb_single[None, :], len(keys), axis=0).astype(np.float16)
            cues = np.repeat(cue_single[None, :], len(keys), axis=0).astype(np.float32)
            results[mode] = (embs, cues)
            continue

        proc_imgs = []
        cues_list = []
        for k in tqdm(keys, desc=f"Prep imgs ({mode})", leave=False):
            im = img_map[k]
            if mode == "clean":
                out_im = im.convert("RGB")
            else:
                sev = rng.uniform(0.55, 1.0) if mode == "mixed" else 0.85
                out_im, _ = corrupt_image(im, rng, mode=mode, severity=sev)
            proc_imgs.append(out_im)
            cues_list.append(compute_image_quality_cues(out_im))

        embs = extractor.encode_images(proc_imgs, batch_size=128).astype(np.float16)
        cues = np.stack(cues_list, axis=0).astype(np.float32)
        results[mode] = (embs, cues)
    return results


def _extract_text_bank(
    extractor: CLIPFeatureExtractor,
    texts: List[str],
    modes: List[str],
    seed: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract text embeddings & quality cues under requested corruption modes."""
    results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mode_idx, mode in enumerate(modes):
        rng = random.Random(seed + 2027 * (mode_idx + 1))
        if mode == "missing":
            emb_single = extractor.encode_texts([""], batch_size=1)[0]
            cue_single = compute_text_quality_cues("")
            embs = np.repeat(emb_single[None, :], len(texts), axis=0).astype(np.float16)
            cues = np.repeat(cue_single[None, :], len(texts), axis=0).astype(np.float32)
            results[mode] = (embs, cues)
            continue

        proc_texts = []
        cues_list = []
        for t in texts:
            if mode == "clean":
                out_t = t
            else:
                sev = rng.uniform(0.55, 1.0) if mode == "mixed" else 0.85
                out_t, _ = corrupt_text(t, rng, mode=mode, severity=sev)
            proc_texts.append(out_t)
            cues_list.append(compute_text_quality_cues(out_t))

        embs = extractor.encode_texts(proc_texts, batch_size=256).astype(np.float16)
        cues = np.stack(cues_list, axis=0).astype(np.float32)
        results[mode] = (embs, cues)
    return results


def build_feature_cache(force: bool = False) -> Path:
    """Run full data prep + CLIP feature extraction and cache arrays to disk."""
    meta_path = CACHE_DIR / "cache_manifest.json"
    if meta_path.exists() and not force:
        print(f"[FeatureExtractor] Cache already exists at {CACHE_DIR}. Skipping extraction.")
        return meta_path

    t0 = time.time()
    from src.data_prep import audit_and_split, load_raw_abo

    ltr, ptr, lte, pte, train_images, test_images = load_raw_abo()
    df_train, df_val, df_test, eda_summary = audit_and_split(ltr, ptr, lte, pte, train_images, test_images)

    extractor = CLIPFeatureExtractor(CLIP_MODEL_NAME)

    def _process_split(
        split_name: str,
        df: pd.DataFrame,
        img_map: dict,
        img_modes: List[str],
        txt_modes: List[str],
        seed: int,
    ):
        print(f"[FeatureExtractor] Processing split '{split_name}' ({len(df)} pairs)...")
        # Unique image keys referenced by this split
        key_set = set()
        for r in df.itertuples(index=False):
            key_set.add((r.left_item_id, r.left_image_id))
            key_set.add((r.right_item_id, r.right_image_id))
        unique_keys = sorted(key_set)
        key_to_idx = {k: i for i, k in enumerate(unique_keys)}

        left_img_idx = np.array(
            [key_to_idx[(r.left_item_id, r.left_image_id)] for r in df.itertuples(index=False)],
            dtype=np.int32,
        )
        right_img_idx = np.array(
            [key_to_idx[(r.right_item_id, r.right_image_id)] for r in df.itertuples(index=False)],
            dtype=np.int32,
        )

        # Unique texts referenced by this split (separately encoding left and right texts)
        left_texts = df["left_text"].tolist()
        right_texts = df["right_text"].tolist()
        unique_texts = sorted(set(left_texts) | set(right_texts))
        txt_to_idx = {t: i for i, t in enumerate(unique_texts)}
        left_txt_idx = np.array([txt_to_idx[t] for t in left_texts], dtype=np.int32)
        right_txt_idx = np.array([txt_to_idx[t] for t in right_texts], dtype=np.int32)

        img_bank = _extract_image_bank(extractor, unique_keys, img_map, img_modes, seed=seed)
        txt_bank = _extract_text_bank(extractor, unique_texts, txt_modes, seed=seed + 500)

        save_dict = {
            "left_img_idx": left_img_idx,
            "right_img_idx": right_img_idx,
            "left_txt_idx": left_txt_idx,
            "right_txt_idx": right_txt_idx,
            "labels": df["label"].to_numpy(dtype=np.float32),
        }
        for m, (embs, cues) in img_bank.items():
            save_dict[f"img_emb_{m}"] = embs
            save_dict[f"img_cue_{m}"] = cues
        for m, (embs, cues) in txt_bank.items():
            save_dict[f"txt_emb_{m}"] = embs
            save_dict[f"txt_cue_{m}"] = cues

        out_file = CACHE_DIR / f"{split_name}_features.npz"
        np.savez(out_file, **save_dict)
        print(f"  -> Saved {out_file.name} ({len(unique_keys)} unique imgs, {len(unique_texts)} unique texts)")

        # Save a few sample test images to disk for case-study visualization and Gradio demo
        if split_name == "test":
            sample_img_dir = DATA_DIR / "test_sample_images"
            sample_img_dir.mkdir(parents=True, exist_ok=True)
            # Save first 600 unique test images referenced in the first 400 pairs for rich case studies
            saved_keys = set()
            for r in df.iloc[:400].itertuples(index=False):
                for iid, imid in [(r.left_item_id, r.left_image_id), (r.right_item_id, r.right_image_id)]:
                    if (iid, imid) not in saved_keys:
                        saved_keys.add((iid, imid))
                        fname = f"{iid}__{imid}.jpg"
                        img_map[(iid, imid)].convert("RGB").save(sample_img_dir / fname, quality=90)
            print(f"  -> Saved {len(saved_keys)} sample test images to {sample_img_dir}")

    _process_split(
        "train",
        df_train,
        train_images,
        img_modes=["clean", "mixed"],
        txt_modes=["clean", "mixed"],
        seed=SEED,
    )
    _process_split(
        "val",
        df_val,
        train_images,
        img_modes=["clean", "mixed"],
        txt_modes=["clean", "mixed"],
        seed=SEED + 10,
    )
    _process_split(
        "test",
        df_test,
        test_images,
        img_modes=["clean", "mixed", "blur", "banner", "occlusion", "missing"],
        txt_modes=["clean", "mixed", "drop", "typo", "spam", "missing"],
        seed=SEED + 20,
    )

    elapsed = time.time() - t0
    manifest = {
        "model_name": CLIP_MODEL_NAME,
        "elapsed_seconds": round(elapsed, 2),
        "device": extractor.device,
        "eda_summary": eda_summary,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[FeatureExtractor] Completed full feature extraction in {elapsed:.1f}s!")
    return meta_path


if __name__ == "__main__":
    build_feature_cache(force=False)
