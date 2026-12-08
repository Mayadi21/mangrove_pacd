"""Arsitektur Swin-Base 384 (Window12) + Strip Pooling Module (SPM) + Aux Spatial Head (MTL)."""

from __future__ import annotations

import math
from typing import Dict

import timm
import torch
import torch.nn as nn


class StripPoolingModule(nn.Module):
    """Strip Pooling Module (SPM) untuk menangkap struktur memanjang buah & daun mangrove.

    Menggabungkan pooling jalur horizontal dan vertikal + Conv1d, lalu membentuk
    gate atensi sigmoid residual terhadap peta fitur masukan.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.h_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.v_pool = nn.AdaptiveAvgPool2d((1, None))

        self.h_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.v_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape

        # Strip pooling horizontal: (B, C, H, 1) -> Conv1d -> perluas ke (B, C, H, W)
        h_feat = self.h_pool(x).squeeze(-1)
        h_feat = self.h_conv(h_feat).unsqueeze(-1).expand(b, c, h, w)

        # Strip pooling vertikal: (B, C, 1, W) -> Conv1d -> perluas ke (B, C, H, W)
        v_feat = self.v_pool(x).squeeze(-2)
        v_feat = self.v_conv(v_feat).unsqueeze(-2).expand(b, c, h, w)

        # Gabungkan kedua arah -> Conv 1x1 + Sigmoid -> atensi residual
        attn = torch.sigmoid(self.gate_conv(h_feat + v_feat))
        return x + x * attn


class AuxiliarySpatialHead(nn.Module):
    """Head konvolusi ringan penghasil logit peta atensi spasial (B, 1, H_feat, W_feat)."""

    def __init__(self, in_channels: int, hidden_channels: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinMangroveMTL(nn.Module):
    """Model Multi-Task Learning tunggal berbasis Swin-Base 384 untuk 3 tugas mangrove.

    Alur: Swin-Base (B, 1024, 12, 12) -> SPM -> cabang Aux Spatial Head (12x12)
    dan GAP + 3 Classification Head (fruit: 2, leaf: 4, ripeness: 2).
    """

    def __init__(
        self,
        backbone_name: str = "swin_base_patch4_window12_384.ms_in22k_ft_in1k",
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        num_fruit_classes: int = 2,
        num_leaf_classes: int = 4,
        num_ripeness_classes: int = 2,
    ) -> None:
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        num_features = getattr(self.backbone, "num_features", None)
        if num_features is None:
            raise RuntimeError(f"Backbone `{backbone_name}` does not expose `num_features`.")
        self.embed_dim: int = int(num_features)

        self.spm = StripPoolingModule(self.embed_dim)
        self.aux_spatial_head = AuxiliarySpatialHead(in_channels=self.embed_dim, hidden_channels=128)
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.head_fruit = self._make_cls_head(self.embed_dim, num_fruit_classes, dropout_rate)
        self.head_leaf = self._make_cls_head(self.embed_dim, num_leaf_classes, dropout_rate)
        self.head_ripeness = self._make_cls_head(self.embed_dim, num_ripeness_classes, dropout_rate)

    @staticmethod
    def _make_cls_head(in_features: int, num_classes: int, dropout_rate: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def _extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """Ekstrak fitur backbone Swin dan pastikan layout tensor berbentuk (B, C, H, W)."""
        feat = self.backbone.forward_features(x)

        if feat.ndim == 4:
            # Swin di timm >= 0.9 umumnya mengeluarkan format NHWC: (B, 12, 12, 1024)
            if feat.shape[-1] == self.embed_dim and feat.shape[1] != self.embed_dim:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            elif feat.shape[1] != self.embed_dim:
                raise RuntimeError(
                    f"Unexpected 4D backbone feature shape {tuple(feat.shape)} "
                    f"for embed_dim={self.embed_dim}"
                )
        elif feat.ndim == 3:
            # Fallback jika backbone mengembalikan urutan token (B, H*W, C)
            b, n, c = feat.shape
            side = int(math.isqrt(n))
            if side * side != n or c != self.embed_dim:
                raise RuntimeError(
                    f"Unexpected 3D backbone feature shape {tuple(feat.shape)} "
                    f"for embed_dim={self.embed_dim}"
                )
            feat = feat.transpose(1, 2).reshape(b, c, side, side).contiguous()
        else:
            raise RuntimeError(f"Unsupported backbone feature ndim={feat.ndim}")

        return feat

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 1. Ekstraksi fitur spasial bersama Swin-Base: (B, 1024, 12, 12)
        spatial_feat = self._extract_spatial_features(x)

        # 2. Penguatan fitur memanjang lewat Strip Pooling Module: (B, 1024, 12, 12)
        spm_feat = self.spm(spatial_feat)

        # 3. Prediksi logit peta spasial (supervisi pasif Task 2): (B, 1, 12, 12)
        spatial_mask = self.aux_spatial_head(spm_feat)

        # 4. Global Average Pooling -> 3 head klasifikasi terpisah
        pooled = self.gap(spm_feat).flatten(1)  # (B, 1024)

        return {
            "fruit": self.head_fruit(pooled),
            "leaf": self.head_leaf(pooled),
            "ripeness": self.head_ripeness(pooled),
            "spatial_mask": spatial_mask,
        }
