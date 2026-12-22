"""Pixel-wise spatial-frequency semantic alignment for ZoomNeXt.

Design invariants:
1) Mid/High are extracted autonomously from two-level Haar DWT.
2) No semantic multiplicative modulation or learned semantic beta is used.
3) Spatial decoder features are detached anchors for training-only pixel-wise
   cross-domain contrastive alignment.
4) Mid has no reverse attention; it remains the internal-texture K/V source.
5) Reverse attention from the original spatial Predictor is High-only and gates
   the High recovery residual.
6) Mid -> High interaction remains Q=High, K/V=Mid.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def haar_dwt2d(x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Differentiable orthonormal Haar DWT: LL, LH, HL, HH."""
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (-a - b + c + d) * 0.5
    hl = (-a + b - c + d) * 0.5
    hh = (a - b - c + d) * 0.5
    return ll, lh, hl, hh


class ConvGNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 groups: int = 1, gn_groups: int = 8, act: bool = True):
        if out_ch % gn_groups:
            raise ValueError(f"out_ch={out_ch} must be divisible by gn_groups={gn_groups}")
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size,
                      padding=kernel_size // 2, groups=groups, bias=False),
            nn.GroupNorm(gn_groups, out_ch),
            *([nn.GELU()] if act else []),
        )


def _resize(x: Tensor, size: Tuple[int, int], mode: str = "bilinear") -> Tensor:
    if x.shape[-2:] == size:
        return x
    if mode in ("area", "nearest"):
        return F.interpolate(x, size=size, mode=mode)
    return F.interpolate(x, size=size, mode=mode, align_corners=False)


def _normalize_per_sample(value: Tensor) -> Tensor:
    peak = value.flatten(1).amax(dim=1).view(-1, 1, 1, 1)
    return (value / (peak + 1e-6)).clamp(0.0, 1.0)


def _gray_stage2(image_rgb: Tensor, stage2_size: Tuple[int, int]) -> Tensor:
    image = image_rgb.float().clamp(0.0, 1.0)
    gray = (0.299 * image[:, 0:1] + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3])
    return _resize(gray, stage2_size, mode="area")


def _eroded_support(mask: Tensor, output_size: Tuple[int, int],
                    erosion_kernel: int) -> Tensor:
    mask_bin = (mask.float() > 0.5).float()
    k = max(1, int(erosion_kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        pad = k // 2
        eroded = 1.0 - F.max_pool2d(1.0 - mask_bin, k, stride=1, padding=pad)
        eroded = eroded.clamp(0.0, 1.0)
    else:
        eroded = mask_bin
    # Do not erase tiny objects: fall back to the un-eroded object if erosion
    # leaves no interior pixel for that sample.
    has_interior = eroded.flatten(1).sum(dim=1).view(-1, 1, 1, 1) > 0
    support = torch.where(has_interior, eroded, mask_bin)
    return _resize(support, output_size, mode="area").clamp(0.0, 1.0)


def build_internal_texture_target(image_rgb: Tensor, mask: Tensor,
                                   output_size: Tuple[int, int],
                                   erosion_kernel: int = 9) -> Tensor:
    """GT Mid target: image mid-band energy restricted to GT object interior.

    The image is reduced to the Stage2 grid (4x the Mid target resolution),
    then two-level Haar DWT is applied. The second-level detail energy is
    normalized and supported only inside the eroded GT object. This supervises
    actual image texture in the object interior, not mask-boundary coefficients.
    """
    with torch.no_grad():
        mid_h, mid_w = int(output_size[0]), int(output_size[1])
        stage2_size = (mid_h * 4, mid_w * 4)
        gray_s2 = _gray_stage2(image_rgb, stage2_size)
        ll1, _lh1, _hl1, _hh1 = haar_dwt2d(gray_s2)
        _ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)
        mid_energy = torch.sqrt(lh2.square() + hl2.square() + hh2.square() + 1e-12)
        mid_energy = _normalize_per_sample(mid_energy)
        support = _eroded_support(mask, output_size, erosion_kernel)
        # Keep a modest interior response even where appearance is very smooth;
        # stronger mid-band texture receives higher target values.
        return (support * (0.20 + 0.80 * mid_energy)).clamp(0.0, 1.0)


def weighted_balanced_bce(logits: Tensor, target: Tensor,
                           spatial_weight: Optional[Tensor] = None,
                           max_pos_weight: float = 8.0,
                           threshold: float = 0.10) -> Tensor:
    """Balanced BCE with optional detached spatial emphasis map."""
    target = target.float().clamp(0.0, 1.0)
    logits = logits.float()
    positive_fraction = (target > threshold).float().mean()
    pos_weight = ((1.0 - positive_fraction) / (positive_fraction + 1e-6)).clamp(
        min=1.0, max=float(max_pos_weight)
    )
    raw = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=pos_weight
    )
    if spatial_weight is None:
        return raw.mean()
    weight = spatial_weight.detach().float().clamp_min(0.0)
    if weight.shape[-2:] != logits.shape[-2:]:
        weight = _resize(weight, logits.shape[-2:], mode="bilinear")
    if weight.shape[1] == 1 and logits.shape[1] != 1:
        weight = weight.expand_as(logits)
    return (raw * weight).sum() / weight.sum().clamp_min(1e-6)



class MidHighReverseAttentionGuidance(nn.Module):
    """V3 Mid->High interaction with High-only reverse-attention recovery.

    There is deliberately NO reverse-attention operation on Mid. Mid remains an
    autonomous texture representation and supplies K/V to the High queries.
    The spatial probability is used only to form High reverse attention.
    """
    def __init__(
        self,
        stage2_channels: int = 128,
        hidden: int = 64,
        attention_heads: int = 4,
        cross_residual_init: float = 0.10,
        cross_residual_max: float = 0.20,
        texture_bias_init: float = 0.10,
        recovery_residual_init: float = 0.05,
        recovery_residual_max: float = 0.10,
        use_rasm: bool = True,
    ):
        super().__init__()
        self.use_rasm = bool(use_rasm)
        if hidden % attention_heads:
            raise ValueError("hidden must be divisible by attention_heads")
        if not 0.0 <= texture_bias_init <= 0.25:
            raise ValueError("texture_bias_init must be in [0, 0.25]")
        if not 0.0 < cross_residual_init < cross_residual_max <= 0.5:
            raise ValueError("invalid cross residual bounds")
        if not 0.0 < recovery_residual_init < recovery_residual_max <= 0.25:
            raise ValueError("invalid recovery residual bounds")

        self.hidden = int(hidden)
        self.attention_heads = int(attention_heads)
        self.head_dim = hidden // attention_heads

        self.mid_encoder = nn.Sequential(
            ConvGNAct(6 * stage2_channels, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            ConvGNAct(hidden, hidden, 1, gn_groups=8),
        )
        self.high_encoder = nn.Sequential(
            ConvGNAct(6 * stage2_channels, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            ConvGNAct(hidden, hidden, 1, gn_groups=8),
        )
        self.high_self_refine = nn.Sequential(
            ConvGNAct(hidden, hidden, 3, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
        )

        # Mid predicts internal texture only. Reverse attention is never applied
        # to this feature or to its texture loss.
        self.texture_head = nn.Sequential(
            ConvGNAct(hidden, 32, 3, gn_groups=8),
            nn.Conv2d(32, 1, 1),
        )

        # Original V3 cross-frequency direction: Q=High, K/V=Mid.
        self.query = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.key = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.value = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.cross_output = ConvGNAct(hidden, hidden, 1, gn_groups=8, act=False)
        self.texture_bias_max = 0.25
        ratio = min(max(texture_bias_init / self.texture_bias_max, 1e-4), 1.0 - 1e-4)
        self.texture_bias_logit = nn.Parameter(torch.logit(torch.tensor(ratio)))

        self.guidance_selector = nn.Sequential(
            ConvGNAct(hidden * 4, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            nn.Conv2d(hidden, 1, 1),
        )
        self.guidance_fusion = nn.Sequential(
            ConvGNAct(hidden * 4, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            ConvGNAct(hidden, hidden, 1, gn_groups=8, act=False),
        )
        self.cross_residual_max = float(cross_residual_max)
        self.cross_residual_logit = nn.Parameter(
            torch.logit(torch.tensor(cross_residual_init / cross_residual_max))
        )

        # Reverse attention is High-only and gates a candidate-selected residual.
        recovery_in = hidden * 4 + 1
        self.recovery_candidate_head = nn.Sequential(
            ConvGNAct(recovery_in, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            nn.Conv2d(hidden, 1, 1),
        )
        self.recovery_delta_head = nn.Sequential(
            ConvGNAct(recovery_in, hidden, 1, gn_groups=8),
            ConvGNAct(hidden, hidden, 3, groups=hidden, gn_groups=8),
            ConvGNAct(hidden, hidden, 1, gn_groups=8, act=False),
        )
        self.recovery_residual_max = float(recovery_residual_max)
        self.recovery_residual_logit = nn.Parameter(
            torch.logit(torch.tensor(recovery_residual_init / recovery_residual_max))
        )

        self.edge_head = nn.Sequential(
            ConvGNAct(hidden, hidden, 3, gn_groups=8),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(hidden, 32, 3, gn_groups=8),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(32, 16, 3, gn_groups=4),
            nn.Conv2d(16, 1, 1),
        )
        self.edge_feature_head = ConvGNAct(hidden, hidden, 3, gn_groups=8)

    @property
    def cross_residual_scale(self) -> Tensor:
        return self.cross_residual_max * torch.sigmoid(self.cross_residual_logit)

    @property
    def recovery_residual_scale(self) -> Tensor:
        return self.recovery_residual_max * torch.sigmoid(self.recovery_residual_logit)

    @staticmethod
    def _subband_input(lh: Tensor, hl: Tensor, hh: Tensor) -> Tensor:
        signed = torch.cat((lh, hl, hh), dim=1)
        return torch.cat((signed, signed.abs()), dim=1)

    def _cross_attention(self, high: Tensor, mid: Tensor,
                         texture_logits: Tensor) -> Tuple[Tensor, Tensor]:
        b, c, hh, wh = high.shape
        hm, wm = mid.shape[-2:]
        nh, nm = hh * wh, hm * wm
        heads, dim = self.attention_heads, self.head_dim
        q = self.query(high).flatten(2).transpose(1, 2)
        q = q.reshape(b, nh, heads, dim).permute(0, 2, 1, 3)
        k = self.key(mid).flatten(2).transpose(1, 2)
        k = k.reshape(b, nm, heads, dim).permute(0, 2, 3, 1)
        v = self.value(mid).flatten(2).transpose(1, 2)
        v = v.reshape(b, nm, heads, dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k) * (dim ** -0.5)
        texture_response = torch.sigmoid(texture_logits.float()).flatten(2).squeeze(1)
        texture_response = texture_response - texture_response.mean(dim=-1, keepdim=True)
        texture_scale = self.texture_bias_max * torch.sigmoid(self.texture_bias_logit)
        texture_bias = texture_scale * texture_response[:, None, None, :]
        attention = torch.softmax(scores.float() + texture_bias, dim=-1).to(v.dtype)
        context = torch.matmul(attention, v)
        context = context.permute(0, 2, 1, 3).reshape(b, nh, c)
        context = context.transpose(1, 2).reshape(b, c, hh, wh)
        return self.cross_output(context), attention

    def forward(self, stage2_feature: Tensor,
                spatial_probability: Tensor) -> Dict[str, Tensor]:
        ll1, lh1, hl1, hh1 = haar_dwt2d(stage2_feature)
        _ll2, lh2, hl2, hh2 = haar_dwt2d(ll1)

        mid = self.mid_encoder(self._subband_input(lh2, hl2, hh2))
        high_raw = self.high_encoder(self._subband_input(lh1, hl1, hh1))
        high_self = self.high_self_refine(high_raw)

        # Spatial probability is only used by RASM when enabled.
        p_high = _resize(
            spatial_probability.detach().float(), high_self.shape[-2:]
        ).clamp(0.0, 1.0)

        texture_logits = self.texture_head(mid)
        cross_context, attention = self._cross_attention(
            high_self, mid, texture_logits
        )

        interaction = torch.cat((
            high_self,
            cross_context,
            high_self * cross_context,
            torch.abs(high_self - cross_context),
        ), dim=1)

        guidance_gate = torch.sigmoid(self.guidance_selector(interaction))
        guidance_delta = torch.tanh(self.guidance_fusion(interaction))
        cross_scale = self.cross_residual_scale.to(dtype=guidance_delta.dtype)

        high_texture_guided = (
            high_self + cross_scale * guidance_gate * guidance_delta
        )

        if self.use_rasm:
            # Original High-only reverse-attention recovery.
            reverse_attention = (1.0 - p_high).detach()

            recovery_interaction = torch.cat((
                high_texture_guided,
                cross_context,
                high_texture_guided * cross_context,
                torch.abs(high_texture_guided - cross_context),
                reverse_attention.to(dtype=high_texture_guided.dtype),
            ), dim=1)

            recovery_candidate_logits = self.recovery_candidate_head(
                recovery_interaction
            )
            recovery_candidate = torch.sigmoid(
                recovery_candidate_logits.float()
            )
            recovery_gate = reverse_attention * recovery_candidate

            recovery_delta = torch.tanh(
                self.recovery_delta_head(recovery_interaction)
            )
            recovery_scale = self.recovery_residual_scale.to(
                dtype=recovery_delta.dtype
            )
            recovery_residual = (
                recovery_scale
                * recovery_gate.to(dtype=recovery_delta.dtype)
                * recovery_delta
            )
            high_recovered = high_texture_guided + recovery_residual

        else:
            # RASM ablation:
            # no reverse-attention gating and no recovery residual.
            # Ones make the edge-loss weighting neutral in the parent model.
            reverse_attention = torch.ones_like(p_high)
            recovery_candidate_logits = torch.zeros_like(p_high)
            recovery_candidate = torch.zeros_like(p_high)
            recovery_gate = torch.zeros_like(p_high)
            recovery_delta = torch.zeros_like(high_texture_guided)
            recovery_residual = torch.zeros_like(high_texture_guided)
            high_recovered = high_texture_guided

        edge_logits = self.edge_head(high_recovered)
        edge_feature = self.edge_feature_head(high_recovered)
        return {
            "mid_feature_raw": mid,
            "mid_feature": mid,
            "high_feature_raw": high_raw,
            "high_self_feature": high_self,
            "high_semantic_feature": high_self,
            "high_texture_guided": high_texture_guided,
            "high_recovered": high_recovered,
            # Match the V3 frequency-branch contract: the fused High feature
            # is the post-recovery representation. The model-level fusion
            # consumes this alias as frequency["high_feature"].
            "high_feature": high_recovered,
            "texture_logits": texture_logits,
            "cross_context": cross_context,
            "cross_attention": attention,
            "guidance_gate": guidance_gate,
            "reverse_attention": reverse_attention,
            "semantic_probability_high": p_high,
            "recovery_candidate_logits": recovery_candidate_logits,
            "recovery_candidate": recovery_candidate,
            "recovery_gate": recovery_gate,
            "recovery_delta": recovery_delta,
            "recovery_residual": recovery_residual,
            "recovery_residual_scale": self.recovery_residual_scale,
            "cross_residual_scale": self.cross_residual_scale,
            "edge_feature": edge_feature,
            "edge_logits": edge_logits,
        }


class PixelwiseCrossDomainAlignment(nn.Module):
    """Project Mid/High features into the detached spatial feature space.

    Spatial decoder features are the fixed semantic anchors. Only the frequency
    branches have learnable projection heads. No scalar enhancement coefficient
    or inference-time GT input is introduced.
    """
    def __init__(self, channels: int = 64, embedding_dim: int = 64):
        super().__init__()
        self.mid_projection = nn.Conv2d(channels, embedding_dim, 1, bias=False)
        self.high_projection = nn.Conv2d(channels, embedding_dim, 1, bias=False)

    def forward(self, spatial_feature: Tensor, mid_feature: Tensor,
                high_feature: Tensor) -> Dict[str, Tensor]:
        with torch.no_grad():
            spatial_mid = _resize(
                spatial_feature.detach().float(), mid_feature.shape[-2:], mode="area"
            )
            spatial_high = _resize(
                spatial_feature.detach().float(), high_feature.shape[-2:], mode="area"
            )
            spatial_mid = F.normalize(spatial_mid, p=2, dim=1, eps=1e-6)
            spatial_high = F.normalize(spatial_high, p=2, dim=1, eps=1e-6)

        mid_embed = F.normalize(
            self.mid_projection(mid_feature.float()), p=2, dim=1, eps=1e-6
        )
        high_embed = F.normalize(
            self.high_projection(high_feature.float()), p=2, dim=1, eps=1e-6
        )
        return {
            "spatial_mid": spatial_mid,
            "mid_embed": mid_embed,
            "spatial_high": spatial_high,
            "high_embed": high_embed,
        }


def _erode_binary(mask: Tensor, kernel_size: int) -> Tensor:
    mask_bin = (mask.float() > 0.5).float()
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    if k == 1:
        return mask_bin
    pad = k // 2
    eroded = 1.0 - F.max_pool2d(1.0 - mask_bin, k, stride=1, padding=pad)
    eroded = eroded.clamp(0.0, 1.0)
    has_interior = eroded.flatten(1).sum(dim=1).view(-1, 1, 1, 1) > 0
    return torch.where(has_interior, eroded, mask_bin)


def build_mid_alignment_labels(
    mask: Tensor,
    output_size: Tuple[int, int],
    erosion_kernel: int = 9,
    support_threshold: float = 0.05,
) -> Tuple[Tensor, Tensor]:
    """Interior-only Mid labels; returns binary labels and valid support."""
    mask_bin = (mask.float() > 0.5).float()
    fg_interior = _erode_binary(mask_bin, erosion_kernel)
    bg_interior = _erode_binary(1.0 - mask_bin, erosion_kernel)
    fg_support = _resize(fg_interior, output_size, mode="area")
    bg_support = _resize(bg_interior, output_size, mode="area")
    fg_valid = fg_support >= float(support_threshold)
    bg_valid = bg_support >= float(support_threshold)
    # If a coarse cell contains any reliable eroded foreground support, treat
    # it as a foreground anchor. This avoids dropping small camouflaged objects
    # merely because background occupies more area in the same feature cell.
    labels = fg_valid.long()
    valid = fg_valid | bg_valid
    return labels, valid


def build_high_boundary_labels(
    mask: Tensor,
    output_size: Tuple[int, int],
    boundary_kernel: int = 17,
    support_threshold: float = 0.01,
) -> Tuple[Tensor, Tensor]:
    """Boundary-band High labels, retaining foreground and background sides."""
    mask_bin = (mask.float() > 0.5).float()
    k = max(3, int(boundary_kernel))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    dilated = F.max_pool2d(mask_bin, k, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - mask_bin, k, stride=1, padding=pad)
    boundary = (dilated - eroded).clamp(0.0, 1.0)
    boundary_support = _resize(boundary, output_size, mode="area")
    foreground_fraction = _resize(mask_bin, output_size, mode="area")
    # Low threshold preserves small-object boundary cells on the coarse High grid.
    labels = (foreground_fraction >= 0.01).long()
    valid = boundary_support >= float(support_threshold)
    return labels, valid


def _sample_indices(indices: Tensor, limit: int) -> Tensor:
    if indices.numel() <= limit:
        return indices
    order = torch.randperm(indices.numel(), device=indices.device)[:limit]
    return indices[order]


def _directional_pixel_nce(
    anchors: Tensor,
    keys: Tensor,
    labels: Tensor,
    valid: Tensor,
    temperature: float,
    max_anchors_per_class: int,
    max_negatives: int,
) -> Tensor:
    losses = []
    zero = anchors.sum() * 0.0
    for cls in (0, 1):
        anchor_idx = torch.nonzero(valid & (labels == cls), as_tuple=False).flatten()
        negative_idx = torch.nonzero(valid & (labels != cls), as_tuple=False).flatten()
        if anchor_idx.numel() == 0 or negative_idx.numel() == 0:
            continue
        anchor_idx = _sample_indices(anchor_idx, max_anchors_per_class)
        negative_idx = _sample_indices(negative_idx, max_negatives)

        anchor = anchors[anchor_idx]
        positive = (anchor * keys[anchor_idx]).sum(dim=1, keepdim=True)
        negative = anchor @ keys[negative_idx].transpose(0, 1)
        logits = torch.cat((positive, negative), dim=1) / float(temperature)
        losses.append(torch.logsumexp(logits, dim=1) - logits[:, 0])

    if not losses:
        return zero
    return torch.cat(losses, dim=0).mean()


def pixelwise_cross_domain_contrastive_loss(
    spatial_embed: Tensor,
    frequency_embed: Tensor,
    mask: Tensor,
    region: str,
    temperature: float = 0.07,
    max_anchors_per_class: int = 128,
    max_negatives: int = 256,
    mid_erosion_kernel: int = 9,
    high_boundary_kernel: int = 17,
) -> Tensor:
    """Bidirectional pixel-wise cross-domain InfoNCE.

    Positive: same image, same spatial location, different domain.
    Negatives: opposite GT semantic class. GT is used only to construct this
    training loss; no mask is required by the inference path.
    """
    if spatial_embed.shape != frequency_embed.shape:
        raise ValueError(
            f"embedding shape mismatch: {spatial_embed.shape} vs {frequency_embed.shape}"
        )
    if region == "mid":
        labels_map, valid_map = build_mid_alignment_labels(
            mask, spatial_embed.shape[-2:], erosion_kernel=mid_erosion_kernel
        )
    elif region == "high":
        labels_map, valid_map = build_high_boundary_labels(
            mask, spatial_embed.shape[-2:], boundary_kernel=high_boundary_kernel
        )
    else:
        raise ValueError("region must be 'mid' or 'high'")

    batch_losses = []
    for b in range(spatial_embed.shape[0]):
        labels = labels_map[b, 0].reshape(-1)
        valid = valid_map[b, 0].reshape(-1)
        spatial = spatial_embed[b].flatten(1).transpose(0, 1)
        frequency = frequency_embed[b].flatten(1).transpose(0, 1)

        s_to_f = _directional_pixel_nce(
            spatial, frequency, labels, valid, temperature,
            max_anchors_per_class, max_negatives
        )
        f_to_s = _directional_pixel_nce(
            frequency, spatial, labels, valid, temperature,
            max_anchors_per_class, max_negatives
        )
        batch_losses.append(0.5 * (s_to_f + f_to_s))

    if not batch_losses:
        return frequency_embed.sum() * 0.0
    return torch.stack(batch_losses).mean()


class FrequencyComplementaryResidualFusion(nn.Module):
    """Residual spatial-frequency fusion; no foreground/background split."""
    def __init__(self, channels: int = 64, residual_init: float = 0.10,
                 residual_max: float = 0.20):
        super().__init__()
        if channels != 64:
            raise ValueError("The current PVTv2-B2 ZoomNeXt decoder uses 64 channels")
        if not 0.0 < residual_init < residual_max <= 0.5:
            raise ValueError("invalid fusion residual bounds")
        self.residual_max = float(residual_max)
        self.mid_projection = ConvGNAct(channels, 32, 1, gn_groups=8)
        self.high_projection = ConvGNAct(channels, 32, 1, gn_groups=8)
        self.edge_projection = ConvGNAct(channels, 16, 1, gn_groups=4)
        self.fusion = nn.Sequential(
            ConvGNAct(channels + 32 + 32 + 16 + 1, channels, 1, gn_groups=8),
            ConvGNAct(channels, channels, 3, gn_groups=8),
            ConvGNAct(channels, channels, 1, gn_groups=8, act=False),
        )
        self.residual_scale_logit = nn.Parameter(
            torch.logit(torch.tensor(residual_init / residual_max))
        )

    @property
    def residual_scale(self) -> Tensor:
        return self.residual_max * torch.sigmoid(self.residual_scale_logit)

    def forward(self, decoder_feature: Tensor, mid_feature: Tensor,
                high_feature: Tensor, edge_feature: Tensor,
                edge_logits: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        size = decoder_feature.shape[-2:]
        mid = _resize(self.mid_projection(mid_feature), size)
        high = _resize(self.high_projection(high_feature), size)
        edge = _resize(self.edge_projection(edge_feature), size)
        edge_probability = _resize(torch.sigmoid(edge_logits.float()), size).to(
            dtype=decoder_feature.dtype
        )
        fusion_input = torch.cat((decoder_feature, mid, high, edge, edge_probability), dim=1)
        delta = torch.tanh(self.fusion(fusion_input))
        scale = self.residual_scale.to(dtype=delta.dtype)
        fusion_residual = scale * delta
        refined = decoder_feature + fusion_residual
        return refined, {
            "fusion_delta": delta,
            "fusion_residual": fusion_residual,
            "fusion_scale": self.residual_scale,
            "edge_probability": edge_probability,
        }



__all__ = [
    "haar_dwt2d",
    "build_internal_texture_target",
    "weighted_balanced_bce",
    "MidHighReverseAttentionGuidance",
    "PixelwiseCrossDomainAlignment",
    "build_mid_alignment_labels",
    "build_high_boundary_labels",
    "pixelwise_cross_domain_contrastive_loss",
    "FrequencyComplementaryResidualFusion",
]
