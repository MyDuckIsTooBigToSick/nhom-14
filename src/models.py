"""Multimodal Product Matching Models & Noise-Robust Losses.

Includes:
  1. UnimodalMatcher (Text-only or Image-only neural baseline)
  2. NaiveMultimodalMatcher (Concat + MLP + standard BCE)
  3. SimpleGatedMatcher (Ablation: feature-only gate without quality cues / cross-modal bridge)
  4. NAMPM (Noise-Adaptive Multimodal Product Matching — Proposed Full Architecture):
     - Visual, Textual & Cross-Modal interaction branches
     - Quality- & Cross-Modal-Consistency-Aware Adaptive Gate (QCA-Gate)
     - Residual reliability-weighted logit fusion
  5. NoiseRobustLoss (Symmetric Cross-Entropy + Warmup Small-Loss Confidence Re-weighting)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1, keepdim=True)


def _pair_interaction(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rich symmetric pair interaction vector: [a*b, |a-b|, cos(a,b)]."""
    prod = a * b
    diff = torch.abs(a - b)
    cos = _cosine_sim(a, b)
    return torch.cat([prod, diff, cos], dim=-1)


class UnimodalMatcher(nn.Module):
    """Unimodal neural product matcher (either text-only or image-only)."""

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 256, modality: str = "text", dropout: float = 0.25):
        super().__init__()
        self.modality = modality
        in_dim = embed_dim * 2 + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        e_i1: torch.Tensor,
        e_i2: torch.Tensor,
        e_t1: torch.Tensor,
        e_t2: torch.Tensor,
        q_i1: Optional[torch.Tensor] = None,
        q_i2: Optional[torch.Tensor] = None,
        q_t1: Optional[torch.Tensor] = None,
        q_t2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.modality == "text":
            feat = _pair_interaction(e_t1, e_t2)
            g_i = torch.zeros((e_t1.size(0), 1), device=e_t1.device)
            g_t = torch.ones((e_t1.size(0), 1), device=e_t1.device)
        else:
            feat = _pair_interaction(e_i1, e_i2)
            g_i = torch.ones((e_i1.size(0), 1), device=e_i1.device)
            g_t = torch.zeros((e_i1.size(0), 1), device=e_i1.device)
        logit = self.net(feat).squeeze(-1)
        return {"logit": logit, "g_img": g_i.squeeze(-1), "g_txt": g_t.squeeze(-1)}


class NaiveMultimodalMatcher(nn.Module):
    """Static concatenation multimodal baseline (no adaptive noise gating)."""

    def __init__(self, embed_dim: int = 512, hidden_dim: int = 384, dropout: float = 0.25):
        super().__init__()
        in_dim = (embed_dim * 2 + 1) * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        e_i1: torch.Tensor,
        e_i2: torch.Tensor,
        e_t1: torch.Tensor,
        e_t2: torch.Tensor,
        q_i1: Optional[torch.Tensor] = None,
        q_i2: Optional[torch.Tensor] = None,
        q_t1: Optional[torch.Tensor] = None,
        q_t2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feat_i = _pair_interaction(e_i1, e_i2)
        feat_t = _pair_interaction(e_t1, e_t2)
        fused = torch.cat([feat_i, feat_t], dim=-1)
        logit = self.net(fused).squeeze(-1)
        half = torch.full((e_i1.size(0),), 0.5, device=e_i1.device)
        return {"logit": logit, "g_img": half, "g_txt": half}


class NAMPM(nn.Module):
    """Noise-Adaptive Multimodal Product Matching (NAM-PM).

    Key architectural components:
      1. Dedicated Visual, Textual, and Cross-Modal interaction encoders.
      2. Quality- & Cross-Modal-Consistency-Aware Adaptive Gate (QCA-Gate):
         Predicts reliability weights (g_img, g_txt) with g_img + g_txt = 1,
         plus cross-modal bridge gate g_cross in [0, 1].
      3. Adaptive Representation + Residual Logit Fusion:
         Fuses both latent embeddings and unimodal branch logits according to
         estimated modality reliability.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        quality_dim: int = 6,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        use_quality_cues: bool = True,
        use_cross_bridge: bool = True,
    ):
        super().__init__()
        self.use_quality_cues = use_quality_cues
        self.use_cross_bridge = use_cross_bridge

        pair_dim = embed_dim * 2 + 1
        self.img_encoder = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.txt_encoder = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Cross-modal bridge (matches left image <-> right text and left text <-> right image)
        cross_in = embed_dim * 2 + 4
        self.cross_encoder = nn.Sequential(
            nn.Linear(cross_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Auxiliary modality-specific heads
        self.img_head = nn.Linear(hidden_dim, 1)
        self.txt_head = nn.Linear(hidden_dim, 1)

        # Diagnostic gate input dimension:
        # 6 cosine/consistency scalars + 2 latent norms + 2 unimodal confidences
        # (+ 4 * quality_dim if use_quality_cues is True)
        gate_in = 10 + (4 * quality_dim if use_quality_cues else 0)
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 3),  # [raw_img_trust, raw_txt_trust, raw_cross_gate]
        )

        # Final fusion classifier
        self.fusion_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        e_i1: torch.Tensor,
        e_i2: torch.Tensor,
        e_t1: torch.Tensor,
        e_t2: torch.Tensor,
        q_i1: Optional[torch.Tensor] = None,
        q_i2: Optional[torch.Tensor] = None,
        q_t1: Optional[torch.Tensor] = None,
        q_t2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Modality-specific encodings
        u_i = _pair_interaction(e_i1, e_i2)
        u_t = _pair_interaction(e_t1, e_t2)
        h_i = self.img_encoder(u_i)
        h_t = self.txt_encoder(u_t)

        z_i = self.img_head(h_i)  # [B, 1]
        z_t = self.txt_head(h_t)  # [B, 1]

        # 2. Cross-modal consistency & bridge features
        s_i12 = _cosine_sim(e_i1, e_i2)
        s_t12 = _cosine_sim(e_t1, e_t2)
        s_it1 = _cosine_sim(e_i1, e_t1)
        s_it2 = _cosine_sim(e_i2, e_t2)
        s_c12 = _cosine_sim(e_i1, e_t2)
        s_c21 = _cosine_sim(e_t1, e_i2)

        if self.use_cross_bridge:
            u_c = torch.cat([e_i1 * e_t2, e_t1 * e_i2, s_it1, s_it2, s_c12, s_c21], dim=-1)
            h_c = self.cross_encoder(u_c)
        else:
            h_c = torch.zeros_like(h_i)

        # 3. Diagnostic features for QCA-Gate
        norm_i = torch.norm(h_i, dim=-1, keepdim=True) / 16.0
        norm_t = torch.norm(h_t, dim=-1, keepdim=True) / 16.0
        conf_i = torch.abs(torch.sigmoid(z_i) - 0.5) * 2.0
        conf_t = torch.abs(torch.sigmoid(z_t) - 0.5) * 2.0

        diag_parts = [s_i12, s_t12, s_it1, s_it2, s_c12, s_c21, norm_i, norm_t, conf_i, conf_t]
        if self.use_quality_cues and q_i1 is not None:
            diag_parts.extend([q_i1, q_i2, q_t1, q_t2])
        diag = torch.cat(diag_parts, dim=-1)

        gate_raw = self.gate_net(diag)
        modality_weights = F.softmax(gate_raw[:, :2], dim=-1)  # sums to 1
        g_img = modality_weights[:, 0:1]
        g_txt = modality_weights[:, 1:2]
        g_cross = torch.sigmoid(gate_raw[:, 2:3]) if self.use_cross_bridge else torch.zeros_like(g_img)

        # 4. Adaptive fusion
        h_weighted = g_img * h_i + g_txt * h_t
        h_joint = torch.cat([h_weighted, g_cross * h_c], dim=-1)
        z_fused = self.fusion_head(h_joint)

        z_final = z_fused + self.res_scale * (g_img * z_i + g_txt * z_t)

        return {
            "logit": z_final.squeeze(-1),
            "logit_img": z_i.squeeze(-1),
            "logit_txt": z_t.squeeze(-1),
            "g_img": g_img.squeeze(-1),
            "g_txt": g_txt.squeeze(-1),
            "g_cross": g_cross.squeeze(-1),
        }


class NoiseRobustLoss(nn.Module):
    """Symmetric Cross-Entropy (SCE) + Warmup Small-Loss Confidence Re-weighting.

    Designed specifically for noisy marketplace training labels:
      - Standard BCE alone memorizes flipped labels quickly.
      - Reverse Cross-Entropy (RCE) bounds the gradient on mislabeled samples.
      - After warmup epochs, samples whose per-item loss far exceeds the batch
        median receive smoothly decayed weights so suspected mislabels cannot
        distort decision boundaries.
    """

    def __init__(
        self,
        alpha: float = 0.65,
        beta: float = 0.35,
        label_clip: float = 1e-3,
        warmup_epochs: int = 4,
        reweight_gamma: float = 1.2,
        min_weight: float = 0.15,
        aux_weight: float = 0.25,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.label_clip = label_clip
        self.warmup_epochs = warmup_epochs
        self.reweight_gamma = reweight_gamma
        self.min_weight = min_weight
        self.aux_weight = aux_weight

    def _sce_per_sample(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # Reverse Cross-Entropy: - (p * log(y_clip) + (1-p) * log(1-y_clip))
        y_clip = targets.clamp(self.label_clip, 1.0 - self.label_clip)
        rce = -(probs * torch.log(y_clip) + (1.0 - probs) * torch.log(1.0 - y_clip))
        # Scale RCE down so magnitudes match BCE cleanly
        return self.alpha * bce + self.beta * (rce * 0.25)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
        img_clean_mask: Optional[torch.Tensor] = None,
        txt_clean_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = outputs["logit"]
        per_sample = self._sce_per_sample(logits, targets)

        if epoch >= self.warmup_epochs:
            with torch.no_grad():
                bce_ref = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                med = torch.median(bce_ref)
                excess = torch.clamp(bce_ref - med, min=0.0)
                weights = torch.clamp(torch.exp(-self.reweight_gamma * excess), min=self.min_weight, max=1.0)
                weights = weights / (weights.mean() + 1e-6)
        else:
            weights = torch.ones_like(per_sample)

        main_loss = (weights * per_sample).mean()

        # Auxiliary supervision on modality branches (masked to only clean modality samples!)
        aux_loss = torch.tensor(0.0, device=logits.device)
        if "logit_img" in outputs and "logit_txt" in outputs and self.aux_weight > 0:
            l_img = self._sce_per_sample(outputs["logit_img"], targets)
            l_txt = self._sce_per_sample(outputs["logit_txt"], targets)
            if img_clean_mask is not None and img_clean_mask.sum() > 0:
                loss_i = (weights * l_img * img_clean_mask).sum() / (img_clean_mask.sum() + 1e-6)
            else:
                loss_i = (weights * l_img).mean()
            if txt_clean_mask is not None and txt_clean_mask.sum() > 0:
                loss_t = (weights * l_txt * txt_clean_mask).sum() / (txt_clean_mask.sum() + 1e-6)
            else:
                loss_t = (weights * l_txt).mean()
            aux_loss = 0.5 * (loss_i + loss_t)

        total_loss = main_loss + self.aux_weight * aux_loss
        return total_loss, weights


# ==============================================================================
# Part 4: Domain-Invariant NAM-PM v2 (Anti-Memorization + Calibration + OOD)
# ==============================================================================

class ResidualMetricAdapter(nn.Module):
    """Low-rank L2-normalized residual projection that preserves pretrained CLIP/mCLIP geometry
    on unseen OOD categories while allowing lightweight continual domain adaptation."""

    def __init__(self, embed_dim: int = 512, bottleneck: int = 64, dropout: float = 0.25):
        super().__init__()
        self.down = nn.Linear(embed_dim, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, embed_dim)
        # Initialize residual gate small so zero-shot geometry starts intact!
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.norm(dim=-1, keepdim=True)
        is_valid = (norm > 1e-6).float()
        delta = self.up(self.drop(self.act(self.norm(self.down(x)))))
        out = x + torch.tanh(self.alpha) * delta
        out = F.normalize(out, dim=-1, eps=1e-6) * is_valid
        return out


class NAMPMv2(nn.Module):
    """Domain-Invariant Noise-Adaptive Multimodal Product Matcher (v2).

    Key anti-memorization upgrades over v1 NAMPM:
      1. Eliminates 1025-dim raw coordinate MLP memorization; uses low-rank ResidualMetricAdapters
         + coordinate-invariant similarity geometry (visual, textual, cross-modal).
      2. Explicitly fuses Multilingual Cross-Encoder & Structural Lexical Alignment features
         (`ce_prob`, `tok_jaccard`, `tok_containment`, `char_ngram_dice`, `alnum_overlap`,
         `alnum_conflict`) through an interpretable QCA-Gate.
      3. Learnable Temperature Scaling (`log_temp`) for well-calibrated probabilities (low ECE).
      4. Built-in uncertainty estimation (predictive entropy + modality disagreement) to drive
         Active Learning & OOD fallback routing.

    Expected `cross_feats` tensor shape: [B, 6] containing:
      [ce_prob, tok_jaccard, tok_containment, char_ngram_dice, alnum_overlap, alnum_conflict]
    """

    CROSS_FEAT_DIM = 6

    def __init__(
        self,
        embed_dim: int = 512,
        quality_dim: int = 6,
        bottleneck: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.quality_dim = quality_dim

        # Lightweight residual metric adapters (only ~65K params each -> resists T0 memorization!)
        self.img_adapter = ResidualMetricAdapter(embed_dim, bottleneck=bottleneck, dropout=dropout)
        self.txt_adapter = ResidualMetricAdapter(embed_dim, bottleneck=bottleneck, dropout=dropout)

        # Modality-specific domain-invariant branch scorers
        # Visual branch input: [cos_i_raw, cos_i_adp, l2_i_adp, abs_diff_q_img_sharp, min_q_img_ok] -> 5
        self.img_branch = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Textual + Cross-Encoder + Structural Lexical branch:
        # [cos_t_raw, cos_t_adp, l2_t_adp, ce_prob, tok_jacc, tok_cont, char_dice, alnum_ov, alnum_conf] -> 9
        self.txt_branch = nn.Sequential(
            nn.Linear(9, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Cross-modal bridge branch: [s_it1, s_it2, s_c12, s_c21, max_cross, min_cross] -> 6
        self.cross_branch = nn.Sequential(
            nn.Linear(6, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden_dim // 2, 1),
        )

        # QCA-Gate: takes 6 similarity/agreement scalars + 2 branch confidences + 4*quality_dim (24) = 32
        gate_in = 8 + 4 * quality_dim
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 3),  # [raw_img_trust, raw_txt_trust, raw_cross_gate]
        )

        # Joint residual calibrator over GATED invariant summaries (symmetric & noise-isolated!)
        # Inputs: [g_img*z_i, g_txt*z_t, g_cross*z_c, g_img, g_txt, g_cross,
        #          g_img*cos_i_adp, g_txt*cos_t_adp, g_txt*ce_prob, g_txt*alnum_ov, g_txt*alnum_conf, eff_disagree] -> 12
        self.joint_head = nn.Sequential(
            nn.Linear(12, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(48, 1),
        )

        # Learnable calibration temperature (logit / temp), initialized to 1.0
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp).clamp(0.35, 5.0)

    def forward(
        self,
        e_i1: torch.Tensor,
        e_i2: torch.Tensor,
        e_t1: torch.Tensor,
        e_t2: torch.Tensor,
        q_i1: torch.Tensor,
        q_i2: torch.Tensor,
        q_t1: torch.Tensor,
        q_t2: torch.Tensor,
        cross_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = e_i1.size(0)
        device = e_i1.device

        # Neutral default cross_feats if caller didn't compute Cross-Encoder yet
        if cross_feats is None:
            cos_t0 = _cosine_sim(e_t1, e_t2).clamp(0.0, 1.0)
            cross_feats = torch.cat(
                [
                    cos_t0,
                    cos_t0 * 0.6,
                    cos_t0 * 0.7,
                    cos_t0 * 0.65,
                    torch.full((B, 1), 0.55, device=device),
                    torch.zeros((B, 1), device=device),
                ],
                dim=-1,
            )

        # 1. Adapted metric projections (preserve zero-norm missing masks!)
        ai1 = self.img_adapter(e_i1)
        ai2 = self.img_adapter(e_i2)
        at1 = self.txt_adapter(e_t1)
        at2 = self.txt_adapter(e_t2)

        # 2. Coordinate-invariant geometric similarities
        cos_i_raw = _cosine_sim(e_i1, e_i2)
        cos_i_adp = _cosine_sim(ai1, ai2)
        l2_i_adp = torch.norm(ai1 - ai2, dim=-1, keepdim=True)

        cos_t_raw = _cosine_sim(e_t1, e_t2)
        cos_t_adp = _cosine_sim(at1, at2)
        l2_t_adp = torch.norm(at1 - at2, dim=-1, keepdim=True)

        # Cross-modal alignment (computed on raw/uncentered CLIP-aligned vectors!)
        s_it1 = _cosine_sim(e_i1, e_t1)
        s_it2 = _cosine_sim(e_i2, e_t2)
        s_c12 = _cosine_sim(e_i1, e_t2)
        s_c21 = _cosine_sim(e_t1, e_i2)
        max_c = torch.maximum(s_c12, s_c21)
        min_c = torch.minimum(s_c12, s_c21)

        # Modality presence indicators from raw quality cues (dim 0 is standardized is_missing)
        # Also detect zero-norm embeddings directly for robustness!
        i_ok = ((e_i1.norm(dim=-1, keepdim=True) > 1e-5) & (e_i2.norm(dim=-1, keepdim=True) > 1e-5)).float()
        t_ok = ((e_t1.norm(dim=-1, keepdim=True) > 1e-5) & (e_t2.norm(dim=-1, keepdim=True) > 1e-5)).float()
        sharp_diff = torch.abs(q_i1[:, 1:2] - q_i2[:, 1:2])

        # 3. Modality branch logits
        img_in = torch.cat([cos_i_raw, cos_i_adp, l2_i_adp, sharp_diff, i_ok], dim=-1)
        z_i = self.img_branch(img_in)

        txt_in = torch.cat([cos_t_raw, cos_t_adp, l2_t_adp, cross_feats], dim=-1)
        z_t = self.txt_branch(txt_in)

        cross_in = torch.cat([s_it1, s_it2, s_c12, s_c21, max_c, min_c], dim=-1)
        z_c = self.cross_branch(cross_in)

        # 4. Mathematically Permutation-Symmetric QCA-Gate: f(A, B) == f(B, A)!
        p_i = torch.sigmoid(z_i)
        p_t = torch.sigmoid(z_t)
        conf_i = torch.abs(p_i - 0.5) * 2.0
        conf_t = torch.abs(p_t - 0.5) * 2.0
        disagreement = torch.abs(p_i - p_t)
        eff_disagree = disagreement * i_ok * t_ok

        q_i_max = torch.maximum(q_i1, q_i2)
        q_i_min = torch.minimum(q_i1, q_i2)
        q_t_max = torch.maximum(q_t1, q_t2)
        q_t_min = torch.minimum(q_t1, q_t2)
        s_it_max = torch.maximum(s_it1, s_it2)
        s_it_min = torch.minimum(s_it1, s_it2)

        gate_in = torch.cat(
            [cos_i_adp, cos_t_adp, s_it_max, s_it_min, max_c, min_c, conf_i, conf_t, q_i_max, q_i_min, q_t_max, q_t_min],
            dim=-1,
        )
        gate_raw = self.gate_net(gate_in)
        w = F.softmax(gate_raw[:, :2], dim=-1)
        g_img = w[:, 0:1]
        g_txt = w[:, 1:2]
        g_cross = torch.sigmoid(gate_raw[:, 2:3])

        # 5. Calibrated Adaptive Fusion (strictly gated so a corrupted modality cannot veto the clean modality!)
        z_weighted = g_img * z_i + g_txt * z_t + 0.35 * g_cross * z_c
        joint_in = torch.cat(
            [
                g_img * z_i,
                g_txt * z_t,
                g_cross * z_c,
                g_img,
                g_txt,
                g_cross,
                g_img * cos_i_adp,
                g_txt * cos_t_adp,
                g_txt * cross_feats[:, 0:1],  # gated ce_prob
                g_txt * cross_feats[:, 4:5],  # gated alnum_overlap
                g_txt * cross_feats[:, 5:6],  # gated alnum_conflict
                eff_disagree,
            ],
            dim=-1,
        )
        z_raw = z_weighted + 0.5 * self.joint_head(joint_in)
        z_cal = z_raw / self.temperature

        # 6. Uncertainty estimation (predictive entropy + modality disagreement)
        prob = torch.sigmoid(z_cal).clamp(1e-6, 1.0 - 1e-6)
        entropy = -(prob * torch.log(prob) + (1.0 - prob) * torch.log(1.0 - prob)) / 0.69314718
        uncertainty = torch.clamp(0.65 * entropy + 0.35 * eff_disagree, 0.0, 1.0)

        return {
            "logit": z_cal.squeeze(-1),
            "raw_logit": z_raw.squeeze(-1),
            "prob": prob.squeeze(-1),
            "logit_img": z_i.squeeze(-1),
            "logit_txt": z_t.squeeze(-1),
            "logit_cross": z_c.squeeze(-1),
            "g_img": g_img.squeeze(-1),
            "g_txt": g_txt.squeeze(-1),
            "g_cross": g_cross.squeeze(-1),
            "uncertainty": uncertainty.squeeze(-1),
            "disagreement": eff_disagree.squeeze(-1),
        }


def fit_temperature_scaling(
    model: NAMPMv2,
    raw_logits: torch.Tensor,
    targets: torch.Tensor,
    max_iter: int = 80,
) -> float:
    """Optimize `model.log_temp` on held-out validation logits via NLL minimization to minimize ECE."""
    logits_det = raw_logits.detach().float()
    y_det = targets.detach().float()
    log_t = nn.Parameter(model.log_temp.detach().clone().float())
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=max_iter)

    def _closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.35, 5.0)
        loss = F.binary_cross_entropy_with_logits(logits_det / temp, y_det)
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        model.log_temp.copy_(log_t.detach().to(model.log_temp.device))
    return float(model.temperature.item())
