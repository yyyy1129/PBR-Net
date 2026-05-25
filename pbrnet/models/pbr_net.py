#!/usr/bin/env python
"""Core code for the compact PBR-Net architecture.

This file implements the paper-facing PBR-Net architecture:

    Hierarchical encoder
      + HSSA shallow spectral adaptation
      + compact prototype-based material evidence bridge
      + lightweight SGM decoder guidance

The implementation is kept compact so that the released code matches the
architecture described in the manuscript.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _stage_tuple(stages, default: tuple[int, ...]) -> tuple[int, ...]:
    if stages is None:
        return default
    if isinstance(stages, str):
        text = stages.strip().strip("[]()")
        if not text:
            return tuple()
        return tuple(int(part.strip()) for part in text.split(",") if part.strip())
    return tuple(int(stage) for stage in stages)


class MultiFrequencyChannelAttentionLite(nn.Module):
    """Lightweight multi-frequency channel calibration for HSI encoder maps."""

    def __init__(self, channels: int, dct_size: int = 7, reduction: int = 16):
        super().__init__()
        self.dct_size = dct_size
        hidden = max(channels // reduction, 4)
        self.register_buffer("bases", self._build_bases(dct_size), persistent=False)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

    @staticmethod
    def _dct_basis(size: int, u: int, v: int) -> torch.Tensor:
        yy = torch.arange(size, dtype=torch.float32)
        xx = torch.arange(size, dtype=torch.float32)
        y_term = torch.cos(torch.pi * u * (yy + 0.5) / size)
        x_term = torch.cos(torch.pi * v * (xx + 0.5) / size)
        alpha_u = (1.0 / size) ** 0.5 if u == 0 else (2.0 / size) ** 0.5
        alpha_v = (1.0 / size) ** 0.5 if v == 0 else (2.0 / size) ** 0.5
        return alpha_u * alpha_v * torch.outer(y_term, x_term)

    @classmethod
    def _build_bases(cls, size: int) -> torch.Tensor:
        coords = ((0, 0), (0, 1), (1, 0), (1, 1))
        return torch.stack([cls._dct_basis(size, u, v) for u, v in coords], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, (self.dct_size, self.dct_size))
        responses = []
        for basis in self.bases:
            basis = basis.view(1, 1, self.dct_size, self.dct_size)
            responses.append((pooled * basis).sum(dim=(-2, -1), keepdim=True))
        stats = torch.stack(responses, dim=0).mean(dim=0)
        return x * torch.sigmoid(self.mlp(stats))


class HybridSpectralShapeAttention2d(nn.Module):
    """HSSA: partial shallow spectral-shape adaptation.

    The branch models local channel relation, shuffled channel-group relation,
    first-order spectral slope, second-order spectral curve, and compact
    frequency statistics. Only a partial channel branch is updated; the
    remaining channels stay on the identity path.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        reduction: int = 16,
        branch_ratio: float = 0.5,
        shuffle_groups: int = 4,
    ):
        super().__init__()
        branch_channels = max(int(round(channels * branch_ratio)), 16)
        branch_channels = min(branch_channels, channels)
        self.branch_channels = branch_channels
        self.identity_channels = channels - branch_channels
        self.shuffle_groups = max(1, min(shuffle_groups, branch_channels))

        padding = kernel_size // 2
        self.base_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.shuffle_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.slope_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.curve_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)

        hidden = max(branch_channels // 4, 4)
        self.value_proj = nn.Sequential(
            nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False),
        )
        self.freq = MultiFrequencyChannelAttentionLite(branch_channels, dct_size=7, reduction=reduction)
        self.mix_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(branch_channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, branch_channels, kernel_size=1, bias=True),
        )

    def _shuffle_descriptor(self, desc: torch.Tensor) -> torch.Tensor:
        b, _, c = desc.shape
        groups = self.shuffle_groups
        while c % groups != 0 and groups > 1:
            groups -= 1
        if groups <= 1:
            return desc
        desc = desc.view(b, groups, c // groups)
        return desc.transpose(1, 2).contiguous().view(b, 1, c)

    @staticmethod
    def _spectral_slope(desc: torch.Tensor) -> torch.Tensor:
        slope = desc[..., 1:] - desc[..., :-1]
        return F.pad(slope, (1, 0), mode="replicate")

    @classmethod
    def _spectral_curve(cls, desc: torch.Tensor) -> torch.Tensor:
        slope = cls._spectral_slope(desc)
        curve = slope[..., 1:] - slope[..., :-1]
        return F.pad(curve, (1, 0), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_branch = x[:, : self.branch_channels]
        desc = F.adaptive_avg_pool2d(x_branch, 1).view(x.shape[0], 1, self.branch_channels)
        shuffled = self._shuffle_descriptor(desc)
        slope = self._spectral_slope(desc)
        curve = self._spectral_curve(desc)

        relation_gate = torch.sigmoid(
            self.base_conv(desc)
            + self.shuffle_conv(shuffled)
            + self.slope_conv(slope)
            + self.curve_conv(curve)
        )
        relation = self.value_proj(x_branch) * relation_gate.view(x.shape[0], self.branch_channels, 1, 1)

        rel_res = relation - x_branch
        freq_res = self.freq(x_branch) - x_branch
        gate = torch.sigmoid(self.mix_gate(x_branch))
        branch_res = gate * rel_res + (1.0 - gate) * freq_res

        if self.identity_channels > 0:
            identity_res = torch.zeros_like(x[:, self.branch_channels :])
            return torch.cat([branch_res, identity_res], dim=1)
        return branch_res


class LiteSpectralShapeAttention2d(nn.Module):
    """Lite HSSA with only value, spectral slope, and spectral curvature cues."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 7,
        branch_ratio: float = 0.5,
    ):
        super().__init__()
        branch_channels = max(int(round(channels * branch_ratio)), 16)
        branch_channels = min(branch_channels, channels)
        self.branch_channels = branch_channels
        self.identity_channels = channels - branch_channels

        padding = kernel_size // 2
        self.value_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.slope_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.curve_conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.value_proj = nn.Conv2d(branch_channels, branch_channels, kernel_size=1, bias=False)

    @staticmethod
    def _spectral_slope(desc: torch.Tensor) -> torch.Tensor:
        slope = desc[..., 1:] - desc[..., :-1]
        return F.pad(slope, (1, 0), mode="replicate")

    @classmethod
    def _spectral_curve(cls, desc: torch.Tensor) -> torch.Tensor:
        slope = cls._spectral_slope(desc)
        curve = slope[..., 1:] - slope[..., :-1]
        return F.pad(curve, (1, 0), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_branch = x[:, : self.branch_channels]
        desc = F.adaptive_avg_pool2d(x_branch, 1).view(x.shape[0], 1, self.branch_channels)
        slope = self._spectral_slope(desc)
        curve = self._spectral_curve(desc)
        shape_gate = torch.sigmoid(
            self.value_conv(desc) + self.slope_conv(slope) + self.curve_conv(curve)
        )
        branch_res = self.value_proj(x_branch) * shape_gate.view(x.shape[0], self.branch_channels, 1, 1) - x_branch

        if self.identity_channels > 0:
            identity_res = torch.zeros_like(x[:, self.branch_channels :])
            return torch.cat([branch_res, identity_res], dim=1)
        return branch_res


class SegFormerEncoderHSSAAdapter(nn.Module):
    """Apply HSSA only to selected shallow SegFormer stages."""

    def __init__(
        self,
        stage_channels: Sequence[int],
        stages: tuple[int, ...] = (0, 1),
        kernel_size: int = 7,
        scale_init: float = 1e-3,
        lite: bool = False,
    ):
        super().__init__()
        active_stages = set(stages)
        self.blocks = nn.ModuleDict()
        self.scales = nn.ParameterDict()
        for idx, channels in enumerate(stage_channels):
            if idx not in active_stages:
                continue
            key = str(idx)
            if lite:
                self.blocks[key] = LiteSpectralShapeAttention2d(
                    channels,
                    kernel_size=kernel_size,
                    branch_ratio=0.5,
                )
            else:
                self.blocks[key] = HybridSpectralShapeAttention2d(
                    channels,
                    kernel_size=kernel_size,
                    reduction=16,
                    branch_ratio=0.5,
                    shuffle_groups=4,
                )
            self.scales[key] = nn.Parameter(torch.full((1, channels, 1, 1), scale_init))

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = []
        for idx, feat in enumerate(features):
            key = str(idx)
            if key not in self.blocks:
                outputs.append(feat)
                continue
            residual = self.blocks[key](feat)
            outputs.append(feat + residual * self.scales[key])
        return outputs


class CompactMaterialPrototypeBridge(nn.Module):
    """PBRB: prototype-based material evidence bridge.

    The bridge maps shallow spectral evidence and deep semantic evidence into
    compact material and semantic tokens, then produces a guidance map for
    decoder modulation.
    """

    def __init__(
        self,
        stage_channels: Sequence[int],
        embed_dim: int,
        stages: tuple[int, ...] = (0, 1, 2, 3),
        reduction: int = 4,
        num_heads: int = 8,
        token_size: int = 2,
        material_tokens: int = 8,
        scale_init: float = 1e-3,
        mlp_ratio: float = 1.25,
    ):
        super().__init__()
        active = tuple(idx for idx in _stage_tuple(stages, (0, 1, 2, 3)) if 0 <= idx < len(stage_channels))
        if len(active) < 2:
            active = (0, min(1, len(stage_channels) - 1))
        split = max(1, len(active) // 2)
        self.spectral_stages = active[:split]
        self.semantic_stages = active[split:] or active[-1:]
        self.active_stages = tuple(dict.fromkeys(self.spectral_stages + self.semantic_stages))
        self.token_size = token_size
        self.eps = 1e-6

        self.proj = nn.ModuleDict()
        for idx in self.active_stages:
            self.proj[str(idx)] = nn.Sequential(
                nn.Conv2d(stage_channels[idx], embed_dim, kernel_size=1, bias=False),
                nn.GELU(),
            )

        hidden = max(embed_dim // reduction, 32)
        mlp_hidden = max(int(embed_dim * mlp_ratio), embed_dim)
        self.spectral_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(self.spectral_stages), embed_dim, kernel_size=1, bias=False),
            nn.GELU(),
        )
        self.semantic_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(self.semantic_stages), embed_dim, kernel_size=1, bias=False),
            nn.GELU(),
        )
        self.material_selector = nn.Sequential(
            nn.Conv2d(embed_dim * 2, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, material_tokens, kernel_size=1, bias=True),
        )
        self.query_norm = nn.LayerNorm(embed_dim)
        self.evidence_norm = nn.LayerNorm(embed_dim)
        self.update_norm = nn.LayerNorm(embed_dim)
        self.material_query = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.token_mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden, bias=True),
            nn.GELU(),
            nn.Linear(mlp_hidden, embed_dim, bias=True),
        )
        self.context_project = nn.Sequential(
            nn.Conv2d(embed_dim, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, embed_dim, kernel_size=1, bias=True),
        )
        self.context_scale = nn.Parameter(torch.full((1, embed_dim, 1, 1), scale_init))
        self.output_norm = nn.GroupNorm(1, embed_dim)

    def _project_group(
        self,
        features: list[torch.Tensor],
        stages: tuple[int, ...],
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        maps = []
        for idx in stages:
            feat = self.proj[str(idx)](features[idx])
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            maps.append(feat)
        return torch.cat(maps, dim=1)

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, (self.token_size, self.token_size))
        return pooled.flatten(2).transpose(1, 2)

    def _token_map(self, tokens: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        b, _, c = tokens.shape
        pooled = tokens.transpose(1, 2).reshape(b, c, self.token_size, self.token_size)
        return F.interpolate(pooled, size=target_size, mode="bilinear", align_corners=False)

    def _select_material_tokens(self, logits: torch.Tensor, spectral_map: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(logits.flatten(2), dim=-1)
        values = spectral_map.flatten(2).transpose(1, 2)
        return torch.bmm(weights, values)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        spectral_map = self.spectral_fuse(self._project_group(features, self.spectral_stages, target_size))
        semantic_map = self.semantic_fuse(self._project_group(features, self.semantic_stages, target_size))

        material_logits = self.material_selector(torch.cat([spectral_map, semantic_map], dim=1))
        material_tokens = self.evidence_norm(self._select_material_tokens(material_logits, spectral_map))
        semantic_tokens = self._tokens(semantic_map)

        context_tokens, _ = self.material_query(
            self.query_norm(semantic_tokens),
            material_tokens,
            material_tokens,
            need_weights=False,
        )
        semantic_tokens = semantic_tokens + context_tokens
        semantic_tokens = semantic_tokens + self.token_mlp(self.update_norm(semantic_tokens))

        context_map = self.context_project(self._token_map(semantic_tokens, target_size))
        guidance = semantic_map + self.context_scale * context_map
        return self.output_norm(guidance)


class SpectralGuidedDecoderModulation(nn.Module):
    """SGM: lightweight decoder modulation with identity-start residual scale."""

    def __init__(self, channels: int, reduction: int = 8, scale_init: float = 1e-3):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), scale_init))

    def forward(self, x: torch.Tensor, guidance: torch.Tensor | None) -> torch.Tensor:
        if guidance is None:
            return x
        guidance = guidance.to(device=x.device, dtype=x.dtype)
        if guidance.shape[-2:] != x.shape[-2:]:
            guidance = F.interpolate(guidance, size=x.shape[-2:], mode="bilinear", align_corners=False)
        channel_gate = torch.sigmoid(self.channel_gate(guidance))
        spatial_gate = torch.sigmoid(self.spatial_gate(torch.cat([x, guidance], dim=1)))
        return x + self.scale * x * channel_gate * spatial_gate


class SegFormerMLPDecoderWithSGM(nn.Module):
    """Minimal SegFormer MLP decoder plus SGM guidance."""

    def __init__(
        self,
        in_channels: Sequence[int],
        embed_dim: int,
        num_classes: int,
        dropout: float = 0.0,
        use_sgm: bool = True,
    ):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(c, embed_dim) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.guidance_fusion = SpectralGuidedDecoderModulation(embed_dim) if use_sgm else nn.Identity()
        self.dropout = nn.Dropout2d(dropout)
        self.pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, features: list[torch.Tensor], guidance: torch.Tensor | None = None) -> torch.Tensor:
        c1, c2, c3, c4 = features
        target_size = c1.shape[-2:]
        outs = []
        for feat, proj in zip((c1, c2, c3, c4), self.proj):
            n, _, h, w = feat.shape
            y = proj(feat.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(n, -1, h, w)
            if y.shape[-2:] != target_size:
                y = F.interpolate(y, size=target_size, mode="bilinear", align_corners=False)
            outs.append(y)
        fused = self.fuse(torch.cat([outs[3], outs[2], outs[1], outs[0]], dim=1))
        if isinstance(self.guidance_fusion, SpectralGuidedDecoderModulation):
            fused = self.guidance_fusion(fused, guidance)
        return self.pred(self.dropout(fused))


@dataclass
class PBRNetCompactConfig:
    stage_channels: tuple[int, int, int, int] = (64, 128, 320, 512)
    embed_dim: int = 256
    num_classes: int = 19
    hssa_stages: tuple[int, ...] = (0, 1)
    bridge_stages: tuple[int, ...] = (0, 1, 2, 3)
    hssa_kernel_size: int = 7
    hssa_scale_init: float = 1e-3
    hssa_lite: bool = False
    bridge_token_size: int = 2
    bridge_material_tokens: int = 8
    bridge_num_heads: int = 8
    bridge_scale_init: float = 1e-3
    decoder_dropout: float = 0.0


class PBRNetCompact(nn.Module):
    """Compact PBR-Net wrapper around any SegFormer-style backbone.

    The backbone must return four feature maps: C1, C2, C3, and C4.
    For the paper experiments, the backbone is SegFormer-B2 with
    stage_channels=(64, 128, 320, 512).
    """

    def __init__(self, backbone: nn.Module, config: PBRNetCompactConfig):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self.hssa = SegFormerEncoderHSSAAdapter(
            config.stage_channels,
            stages=config.hssa_stages,
            kernel_size=config.hssa_kernel_size,
            scale_init=config.hssa_scale_init,
            lite=config.hssa_lite,
        )
        self.bridge = CompactMaterialPrototypeBridge(
            config.stage_channels,
            config.embed_dim,
            stages=config.bridge_stages,
            token_size=config.bridge_token_size,
            material_tokens=config.bridge_material_tokens,
            num_heads=config.bridge_num_heads,
            scale_init=config.bridge_scale_init,
        )
        self.decoder = SegFormerMLPDecoderWithSGM(
            config.stage_channels,
            config.embed_dim,
            config.num_classes,
            dropout=config.decoder_dropout,
            use_sgm=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        features = list(self.backbone(x))
        if len(features) != 4:
            raise ValueError(f"PBRNetCompact expects 4 backbone feature maps, got {len(features)}.")
        features = self.hssa(features)
        guidance = self.bridge(features)
        logits = self.decoder(features, guidance=guidance)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


def build_pbr_net_compact(
    backbone: nn.Module,
    num_classes: int,
    stage_channels: tuple[int, int, int, int] = (64, 128, 320, 512),
    embed_dim: int = 256,
) -> PBRNetCompact:
    """Build the current compact PBR-Net around a supplied SegFormer backbone."""

    config = PBRNetCompactConfig(
        stage_channels=stage_channels,
        embed_dim=embed_dim,
        num_classes=num_classes,
    )
    return PBRNetCompact(backbone=backbone, config=config)
