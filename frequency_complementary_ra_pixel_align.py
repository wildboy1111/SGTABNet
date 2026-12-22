"""PVTv2-B2 ZoomNeXt with pixel-wise spatial-frequency semantic alignment.

Derived from the uploaded V3 source:
- removes the separate weak coarse-semantic head and learned semantic beta;
- uses the original ZoomNeXt Predictor on the unrefined decoder feature to obtain
  the spatial prediction P0 for High-only reverse attention;
- aligns detached spatial decoder features with Mid interior and High boundary
  frequency features using training-only pixel-wise cross-domain InfoNCE;
- keeps the original Mid->High Q=High, K/V=Mid interaction and High recovery.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .zoomnext import PvtV2B2_ZoomNeXt
from .frequency_complementary_ra_pixel_align_modules import (
    FrequencyComplementaryResidualFusion,
    MidHighReverseAttentionGuidance,
    PixelwiseCrossDomainAlignment,
    build_internal_texture_target,
    pixelwise_cross_domain_contrastive_loss,
    weighted_balanced_bce,
)


class PvtV2B2_FrequencyComplementaryRA_PixelAlign_ZoomNeXt(PvtV2B2_ZoomNeXt):
    """V3-derived model with pixel-wise spatial-frequency semantic alignment."""

    def __init__(
        self,
        pretrained: bool = True,
        num_frames: int = 1,
        input_norm: bool = True,
        mid_dim: int = 64,
        siu_groups: int = 4,
        hmu_groups: int = 6,
        use_checkpoint: bool = False,
        final_dice_weight: float = 0.20,
        edge_loss_weight: float = 0.10,
        texture_loss_weight: float = 0.05,
        recovery_mask_loss_weight: float = 0.10,
        alignment_loss_weight: float = 0.01,
        use_mhfsa: bool = True,
        cross_residual_init: float = 0.10,
        cross_residual_max: float = 0.20,
        texture_bias_init: float = 0.10,
        recovery_residual_init: float = 0.05,
        recovery_residual_max: float = 0.10,
        use_rasm: bool = True,
        fusion_residual_init: float = 0.10,
        fusion_residual_max: float = 0.20,
        texture_erosion_kernel: int = 9,
        texture_pos_weight_max: float = 8.0,
        recovery_pos_weight_max: float = 8.0,
        edge_reverse_weight_floor: float = 0.25,
        alignment_temperature: float = 0.07,
        alignment_max_anchors_per_class: int = 128,
        alignment_max_negatives: int = 256,
        alignment_mid_erosion_kernel: int = 9,
        alignment_high_boundary_kernel: int = 17,
    ):
        super().__init__(
            pretrained=pretrained,
            num_frames=num_frames,
            input_norm=input_norm,
            mid_dim=mid_dim,
            siu_groups=siu_groups,
            hmu_groups=hmu_groups,
            use_checkpoint=use_checkpoint,
        )
        if mid_dim != 64:
            raise ValueError("This PVTv2-B2 implementation expects mid_dim=64")

        self.frequency_branch = MidHighReverseAttentionGuidance(
            stage2_channels=int(self.embed_dims[1]),
            hidden=64,
            attention_heads=4,
            cross_residual_init=cross_residual_init,
            cross_residual_max=cross_residual_max,
            texture_bias_init=texture_bias_init,
            recovery_residual_init=recovery_residual_init,
            recovery_residual_max=recovery_residual_max,
            use_rasm=use_rasm,
        )
        self.frequency_fusion = FrequencyComplementaryResidualFusion(
            channels=64,
            residual_init=fusion_residual_init,
            residual_max=fusion_residual_max,
        )
        self.use_mhfsa = bool(use_mhfsa)
        self.semantic_alignment = (
            PixelwiseCrossDomainAlignment(
                channels=mid_dim, embedding_dim=64
            )
            if self.use_mhfsa else None
        )

        self.final_dice_weight = float(final_dice_weight)
        self.edge_loss_weight = float(edge_loss_weight)
        self.texture_loss_weight = float(texture_loss_weight)
        self.recovery_mask_loss_weight = float(recovery_mask_loss_weight)
        self.alignment_loss_weight = float(alignment_loss_weight)
        self.use_rasm = bool(use_rasm)

        self.texture_erosion_kernel = int(texture_erosion_kernel)
        self.texture_pos_weight_max = float(texture_pos_weight_max)
        self.recovery_pos_weight_max = float(recovery_pos_weight_max)
        self.edge_reverse_weight_floor = float(edge_reverse_weight_floor)

        self.alignment_temperature = float(alignment_temperature)
        self.alignment_max_anchors_per_class = int(alignment_max_anchors_per_class)
        self.alignment_max_negatives = int(alignment_max_negatives)
        self.alignment_mid_erosion_kernel = int(alignment_mid_erosion_kernel)
        self.alignment_high_boundary_kernel = int(alignment_high_boundary_kernel)

    def _decode_original_zoomnext(self, data: Dict[str, Tensor]):
        """Original PVTv2-B2 MHSIU/RGPU/decoder flow; also returns reduction_3."""
        l_trans_feats = self.normalize_encoder(data["image_l"])
        m_trans_feats = self.normalize_encoder(data["image_m"])
        s_trans_feats = self.normalize_encoder(data["image_s"])

        l, m, s = (
            self.tra_5(l_trans_feats[3]),
            self.tra_5(m_trans_feats[3]),
            self.tra_5(s_trans_feats[3]),
        )
        lms = self.siu_5(l=l, m=m, s=s)
        x = self.hmu_5(lms)

        l, m, s = (
            self.tra_4(l_trans_feats[2]),
            self.tra_4(m_trans_feats[2]),
            self.tra_4(s_trans_feats[2]),
        )
        lms = self.siu_4(l=l, m=m, s=s)
        x = self.hmu_4(
            lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
        )

        l, m, s = (
            self.tra_3(l_trans_feats[1]),
            self.tra_3(m_trans_feats[1]),
            self.tra_3(s_trans_feats[1]),
        )
        lms = self.siu_3(l=l, m=m, s=s)
        x = self.hmu_3(
            lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
        )

        l, m, s = (
            self.tra_2(l_trans_feats[0]),
            self.tra_2(m_trans_feats[0]),
            self.tra_2(s_trans_feats[0]),
        )
        lms = self.siu_2(l=l, m=m, s=s)
        x = self.hmu_2(
            lms + F.interpolate(x, size=lms.shape[-2:], mode="bilinear", align_corners=False)
        )

        decoder_feature = self.tra_1(x)
        stage2_1x = m_trans_feats[1]  # image_m / reduction_3: Bx128x48x48
        return decoder_feature, stage2_1x

    @staticmethod
    def dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
        probs = torch.sigmoid(logits.float())
        target = target.float().clamp(0.0, 1.0)
        probs = probs.flatten(1)
        target = target.flatten(1)
        intersection = (probs * target).sum(dim=1)
        denominator = probs.sum(dim=1) + target.sum(dim=1)
        return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()

    @staticmethod
    def _edge_loss(edge_logits: Tensor, data: Dict[str, Tensor],
                   reverse_attention: Tensor, weight_floor: float = 0.25) -> Tensor:
        edge = data.get("edge")
        edge_valid = data.get("edge_valid")
        if edge is None or edge_valid is None:
            return edge_logits.new_zeros((), dtype=torch.float32)
        valid = edge_valid.reshape(-1) > 0.5
        if not bool(valid.any()):
            return edge_logits.new_zeros((), dtype=torch.float32)
        target = F.interpolate(
            edge.float()[valid], size=edge_logits.shape[-2:], mode="area"
        ).clamp(0.0, 1.0)
        reverse = F.interpolate(
            reverse_attention[valid].float(), size=edge_logits.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        # Reverse attention is High-only: it reweights native edge supervision
        # at spatially under-attended locations, without touching Mid texture.
        weight = weight_floor + (1.0 - weight_floor) * reverse
        return weighted_balanced_bce(
            edge_logits[valid], target, spatial_weight=weight, max_pos_weight=20.0
        )

    @staticmethod
    def _rms(value: Tensor) -> Tensor:
        return torch.sqrt(value.float().square().mean() + 1e-12)

    def _forward_bundle(self, data: Dict[str, Tensor]) -> Dict[str, Tensor]:
        decoder_feature, stage2_1x = self._decode_original_zoomnext(data)

        # P0 is generated by the original ZoomNeXt Predictor on the untouched
        # spatial decoder feature. It is detached and used only for High RA.
        # No separate coarse head or weak-semantic BCE is introduced.
        with torch.no_grad():
            spatial_logits = self.predictor(decoder_feature)
            spatial_probability = torch.sigmoid(spatial_logits.float())

        # UNCut: frequency-side supervision propagates through reduction_3
        # into the shared spatial encoder.
        frequency = self.frequency_branch(stage2_1x, spatial_probability)

        # The frequency fusion module may use the spatial decoder feature as
        # context, but frequency gradients must not flow back through that
        # context. Keep the original spatial main path trainable through the
        # identity skip below.
        _, fusion_details = self.frequency_fusion(
            decoder_feature=decoder_feature.detach(),
            mid_feature=frequency["mid_feature"],
            high_feature=frequency["high_feature"],
            edge_feature=frequency["edge_feature"],
            edge_logits=frequency["edge_logits"],
        )
        fusion_residual = fusion_details["fusion_residual"]
        refined_decoder = decoder_feature + fusion_residual
        final_logits = self.predictor(refined_decoder)

        mid_rms = self._rms(frequency["mid_feature"])
        high_rms = self._rms(frequency["high_feature"])
        decoder_rms = self._rms(decoder_feature)
        cross_delta = frequency["high_texture_guided"] - frequency["high_semantic_feature"]
        recovery_delta = frequency["recovery_residual"]
        return {
            "logits": final_logits,
            "spatial_logits": spatial_logits,
            "spatial_probability": spatial_probability,
            "decoder_feature": decoder_feature,
            "refined_decoder": refined_decoder,
            "mid_feature_raw": frequency["mid_feature_raw"],
            "mid_feature": frequency["mid_feature"],
            "high_feature_raw": frequency["high_feature_raw"],
            "high_self_feature": frequency["high_self_feature"],
            "high_semantic_feature": frequency["high_semantic_feature"],
            "high_texture_guided": frequency["high_texture_guided"],
            "high_recovered": frequency["high_recovered"],
            "high_feature": frequency["high_feature"],
            "cross_context": frequency["cross_context"],
            "cross_attention": frequency["cross_attention"],
            "guidance_gate": frequency["guidance_gate"],
            "reverse_attention": frequency["reverse_attention"],
            "semantic_probability_high": frequency["semantic_probability_high"],
            "recovery_candidate_logits": frequency["recovery_candidate_logits"],
            "recovery_candidate": frequency["recovery_candidate"],
            "recovery_gate": frequency["recovery_gate"],
            "recovery_delta": frequency["recovery_delta"],
            "recovery_residual": recovery_delta,
            "recovery_residual_scale": frequency["recovery_residual_scale"],
            "cross_residual_scale": frequency["cross_residual_scale"],
            "cross_relative_rms": self._rms(cross_delta) / self._rms(frequency["high_semantic_feature"]),
            "recovery_relative_rms": self._rms(recovery_delta) / self._rms(frequency["high_texture_guided"]),
            "mid_rms": mid_rms,
            "high_rms": high_rms,
            "edge_feature": frequency["edge_feature"],
            "edge_logits": frequency["edge_logits"],
            "texture_logits": frequency["texture_logits"],
            "fusion_relative_rms": self._rms(fusion_residual) / decoder_rms,
            **fusion_details,
        }

    def body(self, data):
        return self._forward_bundle(data)["logits"]

    @torch.no_grad()
    def forward_with_diagnostics(self, data):
        if self.training:
            raise RuntimeError("forward_with_diagnostics requires model.eval()")
        return self._forward_bundle(data)

    def forward(self, data, iter_percentage=1, **kwargs):
        del kwargs
        bundle = self._forward_bundle(data)
        logits = bundle["logits"]
        if not self.training:
            return logits

        mask = data["mask"].float()
        probability = torch.sigmoid(logits.float())
        bce_loss = F.binary_cross_entropy_with_logits(logits.float(), mask, reduction="mean")
        ual_coef = self.get_coef(
            iter_percentage=iter_percentage, method="cos", milestones=(0, 1)
        )
        ual_loss = ual_coef * (1.0 - (2.0 * probability - 1.0).abs().pow(2)).mean()
        dice_loss = self.dice_loss_with_logits(logits, mask)

        reverse_high = bundle["reverse_attention"].detach()
        if self.use_rasm:
            recovery_weight = 0.10 + 0.90 * reverse_high
        else:
            # No RASM weighting: retain ordinary edge supervision.
            recovery_weight = torch.ones_like(reverse_high)

        # Mid texture learning is deliberately independent of reverse attention.
        texture_target = build_internal_texture_target(
            image_rgb=data["image_m"],
            mask=mask,
            output_size=bundle["texture_logits"].shape[-2:],
            erosion_kernel=self.texture_erosion_kernel,
        )
        texture_loss = weighted_balanced_bce(
            bundle["texture_logits"], texture_target,
            spatial_weight=None,
            max_pos_weight=self.texture_pos_weight_max,
        )

        if self.use_rasm:
            recovery_target = F.interpolate(
                mask,
                size=bundle["recovery_candidate_logits"].shape[-2:],
                mode="area",
            ).clamp(0.0, 1.0)

            recovery_mask_loss = weighted_balanced_bce(
                bundle["recovery_candidate_logits"],
                recovery_target,
                spatial_weight=recovery_weight,
                max_pos_weight=self.recovery_pos_weight_max,
            )
        else:
            recovery_mask_loss = logits.new_zeros((), dtype=torch.float32)

        edge_loss = self._edge_loss(
            bundle["edge_logits"], data, reverse_high,
            weight_floor=self.edge_reverse_weight_floor,
        )

        # Optional training-only MHFSA.
        if self.use_mhfsa:
            align_embeddings = self.semantic_alignment(
                bundle["decoder_feature"],
                bundle["mid_feature"],
                bundle["high_self_feature"],
            )
            mid_alignment_loss = pixelwise_cross_domain_contrastive_loss(
                align_embeddings["spatial_mid"],
                align_embeddings["mid_embed"],
                mask,
                region="mid",
                temperature=self.alignment_temperature,
                max_anchors_per_class=self.alignment_max_anchors_per_class,
                max_negatives=self.alignment_max_negatives,
                mid_erosion_kernel=self.alignment_mid_erosion_kernel,
                high_boundary_kernel=self.alignment_high_boundary_kernel,
            )
            high_alignment_loss = pixelwise_cross_domain_contrastive_loss(
                align_embeddings["spatial_high"],
                align_embeddings["high_embed"],
                mask,
                region="high",
                temperature=self.alignment_temperature,
                max_anchors_per_class=self.alignment_max_anchors_per_class,
                max_negatives=self.alignment_max_negatives,
                mid_erosion_kernel=self.alignment_mid_erosion_kernel,
                high_boundary_kernel=self.alignment_high_boundary_kernel,
            )
            alignment_loss = 0.5 * (
                mid_alignment_loss + high_alignment_loss
            )
        else:
            mid_alignment_loss = logits.new_zeros((), dtype=torch.float32)
            high_alignment_loss = logits.new_zeros((), dtype=torch.float32)
            alignment_loss = logits.new_zeros((), dtype=torch.float32)

        total_loss = (
            bce_loss
            + ual_loss
            + self.final_dice_weight * dice_loss
            + self.edge_loss_weight * edge_loss
            + self.texture_loss_weight * texture_loss
            + self.recovery_mask_loss_weight * recovery_mask_loss
        )

        # MHFSA is an optional training objective.
        # When disabled, no alignment loss is added to the total objective.
        if self.use_mhfsa:
            total_loss = (
                total_loss
                + self.alignment_loss_weight * alignment_loss
            )

        loss_str = (
            f"bce:{bce_loss.detach().item():.5f} "
            f"powual_{ual_coef:.5f}:{ual_loss.detach().item():.5f} "
            f"dice_{self.final_dice_weight:.2f}:{dice_loss.detach().item():.5f} "
            f"edge_high_ra_{self.edge_loss_weight:.2f}:{edge_loss.detach().item():.5f} "
            f"mid_texture_no_ra_{self.texture_loss_weight:.2f}:{texture_loss.detach().item():.5f} "
            f"high_recovery_{self.recovery_mask_loss_weight:.2f}:{recovery_mask_loss.detach().item():.5f} "
            f"mid_align:{mid_alignment_loss.detach().item():.5f} "
            f"high_boundary_align:{high_alignment_loss.detach().item():.5f} "
            f"align_{self.alignment_loss_weight:.2f}:{alignment_loss.detach().item():.5f} "
            f"cross_scale:{bundle['cross_residual_scale'].detach().item():.4f} "
            f"cross_rel_rms:{bundle['cross_relative_rms'].detach().item():.4f} "
            f"recovery_scale:{bundle['recovery_residual_scale'].detach().item():.4f} "
            f"recovery_rel_rms:{bundle['recovery_relative_rms'].detach().item():.4f} "
            f"reverse_mean:{reverse_high.mean().detach().item():.4f} "
            f"recovery_gate_mean:{bundle['recovery_gate'].mean().detach().item():.4f} "
            f"fusion_scale:{bundle['fusion_scale'].detach().item():.4f} "
            f"fusion_rel_rms:{bundle['fusion_relative_rms'].detach().item():.4f}"
        )
        return {
            "vis": {"sal": probability.detach()},
            "loss": total_loss,
            "loss_str": loss_str,
        }


__all__ = ["PvtV2B2_FrequencyComplementaryRA_PixelAlign_ZoomNeXt"]
