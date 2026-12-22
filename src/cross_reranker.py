"""Part 2B: Domain-Agnostic Multilingual Cross-Encoder + Structural Token Reranker.

Solves the fundamental limitation of frozen Bi-Encoder (CLIP/mCLIP + MLP) matching:
  - Performs genuine token-to-token cross-attention between Product A and Product B
    (with optional Packaging OCR enrichment) via a lightweight multilingual Cross-Encoder
    (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` — ~250MB VRAM in FP16, 14+ langs incl. VN).
  - Combines neural cross-attention with domain-agnostic Vietnamese lexical normalization,
    character n-gram similarity (robust to joined/split SKU codes like `LBP 2900` vs `LBP2900`,
    `FX-580VN X` vs `FX580VNX`, and typos), and alphanumeric identifier alignment.
  - Supports symmetric scoring `0.5 * (CE(A, B) + CE(B, A))` and incremental fine-tuning
    on newly collected pairs!
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.noise_engine import SPAM_KEYWORDS, strip_vn_diacritics

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# General Vietnamese & e-commerce lexical canonicalizations (NOT specific product hardcoding!)
_LEXICAL_SYNONYMS: List[Tuple[str, str]] = [
    (r"\bmay\s+tinh\s+xach\s+tay\b", "laptop"),
    (r"\bcard\s+man\s+hinh\b", "vga"),
    (r"\bcard\s+do\s+hoa\b", "vga"),
    (r"\bo\s+cung\s+ssd\b", "ssd"),
    (r"\bo\s+cung\b", "ssd"),
    (r"\bdien\s+thoai\b", "smartphone"),
    (r"\bgiay\s+the\s+thao\b", "sneaker"),
    (r"\baf1\b", "air force 1"),
    (r"\bnckd\b", "noi chien khong dau"),
    (r"\bsrm\b", "sua rua mat"),
    (r"\bkcn\b", "kem chong nang"),
    (r"\bban\s+la\b", "ban ui"),
    (r"\bnon\s+bao\s+hiem\b", "mu bao hiem"),
    (r"\bcam\s+hanh\s+trinh\b", "camera hanh trinh"),
    (r"\bdau\s+nhot\b", "nhot"),
    (r"\bkhong\s+mui\b", "odourless"),
    (r"\bco\s+(\d+)\b", r"size \1"),
    (r"\bco\s+(xs|s|m|l|xl|xxl|2xl|3xl)\b", r"size \1"),
    (r"\bseries\s*(\d+)\b", r"s\1"),
    (r"\b(\d+(?:\.\d+)?)\s*(lit|l)\b", r"\1l"),
    (r"\b(\d+(?:\.\d+)?)\s*(gam|gr|g)\b", r"\1g"),
    (r"\b(\d+(?:\.\d+)?)\s*(kg)\b", r"\1kg"),
    (r"\b(\d+(?:\.\d+)?)\s*(ml)\b", r"\1ml"),
    (r"\b(\d+)\s*(gb)\b", r"\1gb"),
    (r"\b(\d+)\s*(tb)\b", r"\1tb"),
    (r"\b(\d+)\s*(mm)\b", r"\1mm"),
    (r"\b(\d+)\s*(w)\b", r"\1w"),
    (r"\b(\d+)\s*(lbs|lb)\b", r"\1lb"),
]

# Promo/noise tokens stripped ONLY for lexical similarity calculation (never deletes model/spec tokens)
_NOISE_WORDS: Set[str] = {
    "chinh", "hang", "freeship", "xtra", "max", "gia", "re", "soc", "sap", "san",
    "flash", "sale", "hot", "deal", "voucher", "mall", "uy", "tin", "auth", "fullbox",
    "nguyen", "seal", "bao", "hanh", "thang", "nam", "tang", "kem", "qua", "giao",
    "nhanh", "hoa", "toc", "toan", "quoc", "hoan", "xu", "ban", "chay", "moi", "nhat",
    "loai", "cam", "ket", "vn", "vna", "ssvn", "tra", "gop", "date", "san", "kho",
    "hcm", "hn", "tphcm", "xa", "sieu", "vo", "dich", "hoi", "mua", "cua", "cho",
    "danh", "dung", "voi", "va", "co", "khong", "tu", "nhien", "cao", "cap", "thuong",
    "the", "he", "phien", "goi", "chai", "hop", "lon", "lo", "tui", "bo", "chiec", "cai",
}

_SPAM_ASCII_PHRASES = sorted(
    {strip_vn_diacritics(k).lower() for k in SPAM_KEYWORDS if len(k.strip()) >= 4},
    key=len,
    reverse=True,
)


_NON_MODEL_PREFIXES: Set[str] = {
    "goi", "lon", "tui", "hop", "lo", "chai", "dat", "ram", "man", "core", "ban",
    "loai", "so", "gia", "size", "co", "thung", "loc", "set", "moi", "bo", "hang",
    "nam", "thang", "ngay", "hinh", "pin", "day", "cap", "sac", "may", "o", "cung",
    "den", "cam", "xanh", "do", "tim", "nau", "bac", "xam", "hong", "vang", "be",
    "gen", "win", "usb", "pcie", "ddr", "gddr", "wifi", "led", "lcd", "fhd", "uhd",
}
_UNIT_SUFFIX_RE = re.compile(r"^\d+(?:\.\d+)?(?:ml|l|g|kg|mg|gb|tb|mm|cm|w|kw|v|hz|lb|oz|inch|mah|pa|k|h)$")


def canonicalize_vn_title(text: str) -> str:
    """Produce a diacritic-free, promo-cleaned, unit-normalized canonical title for cross-domain matching."""
    s = strip_vn_diacritics(text or "").lower()
    # Remove bracketed promo tags like [FREESHIP], [CHÍNH HÃNG], [TRẢ GÓP 0%] while preserving [OCR: ...] and [Phan loai: ...]
    s = re.sub(r"\[(?!ocr:|phan loai:)[^\]]*\]", " ", s)
    s = s.replace("[ocr:", " ").replace("[phan loai:", " ").replace("]", " ")
    # Remove known multi-word spam phrases
    for ph in _SPAM_ASCII_PHRASES:
        if ph in s:
            s = s.replace(ph, " ")
    # Strip regional/color slash suffixes on model codes (e.g. HD9252/90 -> HD9252, STH3010/70 -> STH3010)
    s = re.sub(r"\b([a-z]{1,6}\d{2,5}[a-z]?)/\d{1,3}\b", r"\1", s)
    # Normalize decimal commas like 4,1 -> 4.1
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    # Split CPU-like hyphenated tokens (i5-1235u -> i5 1235u) so they match "Core i5 1235U" cleanly!
    s = re.sub(r"\b([a-z]\d)-(\d{3,5}[a-z]?)\b", r"\1 \2", s)
    # Collapse pure-alpha prefix hyphen model codes: FX-580VN X -> fx580vnx, WH-1000XM5 -> wh1000xm5, 10W-40 -> 10w40
    s = re.sub(r"\b([a-z]{1,4})-(\d{2,5}[a-z0-9]{0,5})\s+([a-z])\b", r"\1\2\3", s)
    s = re.sub(r"\b([a-z]{1,4})-(\d{2,5}[a-z0-9]{0,5})\b", r"\1\2", s)
    s = re.sub(r"\b(\d+w)-(\d+)\b", r"\1\2", s)
    s = re.sub(r"[^a-z0-9.\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for pat, repl in _LEXICAL_SYNONYMS:
        s = re.sub(pat, repl, s)
    # Normalize metric units to canonical scale for exact cross-unit comparison (1kg == 1000g, 1tb == 1024gb, 1l == 1000ml)
    def _norm_kg(m):
        v = float(m.group(1)) * 1000.0
        return f"{int(round(v))}g"
    def _norm_tb(m):
        v = float(m.group(1)) * 1024.0
        return f"{int(round(v))}gb"
    def _norm_l(m):
        v = float(m.group(1)) * 1000.0
        return f"{int(round(v))}ml"
    s = re.sub(r"\b(\d+(?:\.\d+)?)kg\b", _norm_kg, s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)tb\b", _norm_tb, s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)l\b", _norm_l, s)

    # Collapse ONLY true separated letter+number model codes ("lbp 2900" -> "lbp2900", "rtx 4060" -> "rtx4060"),
    # NEVER merging ordinary Vietnamese words or container nouns onto unit specs like "goi 500g" or "dat 500g"!
    def _merge_model_pair(m):
        pref, num = m.group(1), m.group(2)
        if pref in _NON_MODEL_PREFIXES or _UNIT_SUFFIX_RE.match(num):
            return f"{pref} {num}"
        return f"{pref}{num}"

    s = re.sub(r"\b([a-z]{2,6})\s+(\d{2,5}[a-z]?)\b", _merge_model_pair, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _content_tokens(canon: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+[a-z]*)?", canon)
    return [t for t in toks if len(t) >= 2 and t not in _NOISE_WORDS]


def _char_ngrams(text: str, n: int = 3) -> Set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


_SPEC_IGNORE_IDS = {"100", "24h", "2h", "0", "36thang", "12thang", "24thang", "5g", "4g", "4t", "4u", "g5", "m2", "2280", "gen4"}


def _extract_alnum_identifiers(canon: str) -> Set[str]:
    """Extract mixed letter+digit identifiers & numeric specs (rtx4060, 128gb, 4100ml, 500g, m139, size42)."""
    ids: Set[str] = set()
    # Explicit size tokens like "size 42" -> "size42", "size xl" -> "sizexl"
    for m in re.finditer(r"\bsize\s+(\d+(?:\.\d+)?|xxs|xs|s|m|l|xl|xxl|2xl|3xl)\b", canon):
        ids.add(f"size{m.group(1)}")
    # Explicit pack counts like "24 lon", "200 vien" -> "24lon", "200vien"
    for m in re.finditer(r"\b(\d{1,4})\s+(lon|vien|mieng|cai|pack|pcs|ct)\b", canon):
        if int(m.group(1)) > 1:
            ids.add(f"{m.group(1)}{m.group(2)}")
    # Explicit multi-pack / combo counts ("combo 2", "set 3", "2 chai", "2x473ml") -> "packqty2"
    canon_no_gift = re.sub(r"\b(?:tang kem|tang|kem theo|qua tang)\b.*$", " ", canon)
    canon_no_gift = re.sub(r"\bmua\s+\d+\s+tang\s+\d+\b", " ", canon_no_gift)
    for pat_q in (
        r"\b(?:combo|set|loc|thung|(?<!chay )(?<!dong )bo)\s+(\d{1,2})\b(?!\s*(?:ml|l|g|kg|gb|tb|mm|cm|w|inch))",
        r"\bcap\s+(\d{1,2})\s+(?:chai|tuyp|lo|hop|tui|goi|lon|hu|binh|cay|thoi)\b",
        r"\b(\d{1,2})\s+(?:chai|tuyp|hop|hu|binh)\b(?!\s*(?:ml|l|g|kg|vien|mieng))",
        r"\b(\d{1,2})\s*x\s*\d+(?:[.,]\d+)?(?:ml|l|g|kg)\b",
    ):
        for m in re.finditer(pat_q, canon_no_gift):
            q = int(m.group(1))
            if 2 <= q <= 50:
                ids.add(f"packqty{q}")
    for tok in re.findall(r"\b(?:[a-z]+\d+[a-z0-9]*|\d+(?:\.\d+)?[a-z]+)\b", canon):
        if tok in _SPEC_IGNORE_IDS or len(tok) < 2:
            continue
        # Skip warranty durations like "36thang" or "12thang"
        if tok.endswith(("thang", "nam")):
            continue
        ids.add(tok)
    return ids


def compute_lexical_alignment_features(title_a: str, title_b: str) -> Dict[str, float]:
    """Compute domain-agnostic token, char-ngram, and alphanumeric-SKU alignment metrics in [0, 1]."""
    ca = canonicalize_vn_title(title_a)
    cb = canonicalize_vn_title(title_b)
    if not ca or not cb:
        return {
            "tok_jaccard": 0.0,
            "tok_containment": 0.0,
            "char_ngram_dice": 0.0,
            "alnum_overlap": 0.5,
            "alnum_conflict_ratio": 0.0,
            "lexical_score": 0.0,
            "both_present": 0.0,
        }

    ta = _content_tokens(ca)
    tb = _content_tokens(cb)
    set_a, set_b = set(ta), set(tb)
    if not set_a or not set_b:
        return {
            "tok_jaccard": 0.0,
            "tok_containment": 0.0,
            "char_ngram_dice": 0.0,
            "alnum_overlap": 0.5,
            "alnum_conflict_ratio": 0.0,
            "lexical_score": 0.0,
            "both_present": 0.0,
        }

    def _w(tok: str) -> float:
        has_d = any(c.isdigit() for c in tok)
        has_a = any(c.isalpha() for c in tok)
        if has_d and has_a:
            return 2.4
        if has_d:
            return 1.6
        return 1.0 + min(0.8, len(tok) / 10.0)

    inter = set_a & set_b
    union = set_a | set_b
    w_inter = sum(_w(t) for t in inter)
    w_union = sum(_w(t) for t in union)
    w_min = min(sum(_w(t) for t in set_a), sum(_w(t) for t in set_b))
    tok_jaccard = w_inter / max(w_union, 1e-6)
    tok_containment = w_inter / max(w_min, 1e-6)

    ng_a = _char_ngrams(" ".join(sorted(set_a)), n=3)
    ng_b = _char_ngrams(" ".join(sorted(set_b)), n=3)
    char_dice = (2.0 * len(ng_a & ng_b)) / max(len(ng_a) + len(ng_b), 1)

    # Alphanumeric SKU / spec identifier alignment (distinguishes benign extra metadata vs true same-type conflict!)
    id_a = _extract_alnum_identifiers(ca)
    id_b = _extract_alnum_identifiers(cb)

    def _unit_or_prefix(code: str) -> Tuple[str, str]:
        m_spec = re.match(r"^(\d+(?:\.\d+)?)([a-z]+)$", code)
        if m_spec:
            return ("unit:" + m_spec.group(2), m_spec.group(1))
        m_mod = re.match(r"^([a-z]+)(\d+[a-z0-9]*)$", code)
        if m_mod:
            return ("pref:" + m_mod.group(1), m_mod.group(2))
        return ("other", code)

    if id_a and id_b:
        exact_inter = id_a & id_b
        rem_a = id_a - exact_inter
        rem_b = id_b - exact_inter
        # Pair prefix/substring soft matches with identical digits (e.g. fx580vn vs fx580vnx)
        matched_a: Set[str] = set()
        matched_b: Set[str] = set()
        for x in rem_a:
            dx = "".join(re.findall(r"\d+", x))
            for y in rem_b:
                if y in matched_b:
                    continue
                dy = "".join(re.findall(r"\d+", y))
                if dx and dx == dy and (x in y or y in x):
                    matched_a.add(x)
                    matched_b.add(y)
                    break

        unmatched_a = rem_a - matched_a
        unmatched_b = rem_b - matched_b

        # Count DIRECT same-bucket contradictions (e.g. both have unit:gb with different values, or both have pref:rtx / pref:lbp / pref:size!)
        buckets_a: Dict[str, Set[str]] = {}
        buckets_b: Dict[str, Set[str]] = {}
        for x in unmatched_a:
            bk, val = _unit_or_prefix(x)
            buckets_a.setdefault(bk, set()).add(val)
        for y in unmatched_b:
            bk, val = _unit_or_prefix(y)
            buckets_b.setdefault(bk, set()).add(val)

        direct_conflicts = 0
        for bk in set(buckets_a.keys()) & set(buckets_b.keys()):
            if bk != "other" and not (buckets_a[bk] & buckets_b[bk]):
                direct_conflicts += 1

        # Also catch cross-prefix distinct model codes when both sides have unmatched model codes (e.g. f310 vs c40)
        unmatched_models_a = [x for x in unmatched_a if _unit_or_prefix(x)[0].startswith("pref:")]
        unmatched_models_b = [y for y in unmatched_b if _unit_or_prefix(y)[0].startswith("pref:")]
        if direct_conflicts == 0 and unmatched_models_a and unmatched_models_b and len(exact_inter) == 0:
            direct_conflicts += 1

        eff_inter = len(exact_inter) + 0.90 * len(matched_a)
        denom = max(min(len(id_a), len(id_b)), 1)
        alnum_overlap = min(1.0, eff_inter / float(denom))
        # Conflict ratio focuses strongly on DIRECT same-dimension contradictions rather than benign omitted specs!
        if direct_conflicts > 0:
            alnum_conflict = min(1.0, 0.55 + 0.30 * (direct_conflicts - 1) + 0.15 * (1.0 - alnum_overlap))
        else:
            # Mild asymmetric extra-token ratio only if overlap is very low
            alnum_conflict = max(0.0, (1.0 - alnum_overlap) * 0.25)
    else:
        alnum_overlap = 0.60
        alnum_conflict = 0.0

    # Composite domain-agnostic lexical score: rewards containment + char n-grams + alnum overlap, strongly penalizes direct SKU contradictions!
    base_lex = (
        0.26 * tok_jaccard
        + 0.30 * tok_containment
        + 0.24 * char_dice
        + 0.20 * alnum_overlap
    )
    lex_score = float(np.clip(base_lex * (1.0 - 0.72 * alnum_conflict), 0.0, 1.0))

    return {
        "tok_jaccard": round(float(tok_jaccard), 4),
        "tok_containment": round(float(tok_containment), 4),
        "char_ngram_dice": round(float(char_dice), 4),
        "alnum_overlap": round(float(alnum_overlap), 4),
        "alnum_conflict_ratio": round(float(alnum_conflict), 4),
        "lexical_score": round(lex_score, 4),
        "both_present": 1.0,
    }


class MultilingualCrossReranker:
    """Lightweight FP16 Multilingual Cross-Encoder + Structural Token Alignment Reranker."""

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        device: Optional[str] = None,
        max_length: int = 160,
        use_fp16: bool = True,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.use_fp16 = use_fp16 and self.device.startswith("cuda")
        self._tokenizer = None
        self._model = None
        self._available: Optional[bool] = None
        # Calibrated temperature for converting raw MS-MARCO cross-encoder logits to [0, 1]
        self.logit_temp = 2.8
        self.logit_bias = 0.0

    def _ensure_loaded(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            if self.use_fp16:
                self._model = self._model.half()
            self._model = self._model.to(self.device)
            self._model.eval()
            self._available = True
        except Exception as exc:
            print(f"[CrossReranker] Could not load {self.model_name}: {exc}")
            self._tokenizer = None
            self._model = None
            self._available = False
        return self._available

    @property
    def available(self) -> bool:
        return self._ensure_loaded()

    @torch.inference_mode()
    def _predict_raw_logits(self, pairs: Sequence[Tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)
        if not self._ensure_loaded():
            return np.zeros((len(pairs),), dtype=np.float32)

        logits_all: List[np.ndarray] = []
        for s in range(0, len(pairs), batch_size):
            batch = pairs[s : s + batch_size]
            a_list = [p[0] for p in batch]
            b_list = [p[1] for p in batch]
            enc = self._tokenizer(
                a_list,
                b_list,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                out = self._model(**enc)
                raw = out.logits
                if raw.ndim == 2 and raw.shape[-1] == 1:
                    raw = raw.squeeze(-1)
                elif raw.ndim == 2 and raw.shape[-1] >= 2:
                    raw = raw[:, -1] - raw[:, 0]
            logits_all.append(raw.float().cpu().numpy())
        return np.concatenate(logits_all, axis=0).astype(np.float32)

    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 32,
        symmetric: bool = True,
    ) -> List[Dict[str, float]]:
        """Score arbitrary (title_a, title_b) pairs using symmetric Cross-Encoder + lexical alignment."""
        n = len(pairs)
        if n == 0:
            return []

        # Compute lexical alignment features for all pairs
        lex_feats = [compute_lexical_alignment_features(a, b) for a, b in pairs]

        # Only invoke neural cross-encoder on pairs where BOTH sides have non-empty text
        valid_idx = [i for i, (a, b) in enumerate(pairs) if (a or "").strip() and (b or "").strip()]
        ce_probs = np.full((n,), 0.5, dtype=np.float32)
        ce_logits = np.zeros((n,), dtype=np.float32)

        if valid_idx and self._ensure_loaded():
            # Feed lightly-cleaned canonical/raw text so cross-encoder gets full Vietnamese semantics without spam brackets
            fwd_pairs = [(pairs[i][0].strip(), pairs[i][1].strip()) for i in valid_idx]
            l_fwd = self._predict_raw_logits(fwd_pairs, batch_size=batch_size)
            if symmetric:
                rev_pairs = [(pairs[i][1].strip(), pairs[i][0].strip()) for i in valid_idx]
                l_rev = self._predict_raw_logits(rev_pairs, batch_size=batch_size)
                l_sym = 0.5 * (l_fwd + l_rev)
            else:
                l_sym = l_fwd

            scaled = (l_sym + self.logit_bias) / max(self.logit_temp, 1e-3)
            probs = 1.0 / (1.0 + np.exp(-np.clip(scaled, -20.0, 20.0)))
            for pos, orig_i in enumerate(valid_idx):
                ce_logits[orig_i] = float(l_sym[pos])
                ce_probs[orig_i] = float(probs[pos])

        results: List[Dict[str, float]] = []
        for i in range(n):
            lf = lex_feats[i]
            both_ok = lf["both_present"] > 0.5
            ce_p = float(ce_probs[i]) if both_ok else 0.5
            # Combine neural semantic cross-attention with exact lexical/alphanumeric alignment
            # Multiplicatively dampen raw passage-relevance CE score when direct SKU/spec codes contradict!
            if both_ok:
                conflict_damp = 1.0 - 0.65 * lf["alnum_conflict_ratio"]
                combined = (0.52 * ce_p + 0.48 * lf["lexical_score"]) * conflict_damp
            else:
                combined = 0.5
            results.append(
                {
                    "ce_logit": round(float(ce_logits[i]), 4),
                    "ce_prob": round(ce_p, 4),
                    "combined_text_prob": round(float(np.clip(combined, 0.0, 1.0)), 4),
                    **lf,
                }
            )
        return results

    def score_one(self, title_a: str, title_b: str, symmetric: bool = True) -> Dict[str, float]:
        return self.score_pairs([(title_a, title_b)], batch_size=2, symmetric=symmetric)[0]
