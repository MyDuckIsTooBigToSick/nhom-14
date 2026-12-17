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
