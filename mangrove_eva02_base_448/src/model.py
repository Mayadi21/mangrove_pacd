"""EVA02-Base-448 + Strip Pooling Module (SPM) + Active BBox-Guided Spatial Gating."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn


class StripPoolingModule(nn.Module):
    """Strip Pooling Module (SPM) on 2D spatial feature maps (B, C, H, W).

    Applies horizontal and vertical adaptive strip pooling + 1D convolution,
    re-expands to (H, W), fuses via addition, and applies a residual sigmoid gate.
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
        b, c, h, w = x.shape

        # Horizontal strip pooling: (B, C, H, 1) -> (B, C, H) -> Conv1d -> (B, C, H, W)
        h_feat = self.h_pool(x).squeeze(-1)
        h_feat = self.h_conv(h_feat).unsqueeze(-1).expand(b, c, h, w)

        # Vertical strip pooling: (B, C, 1, W) -> (B, C, W) -> Conv1d -> (B, C, H, W)
        v_feat = self.v_pool(x).squeeze(-2)
        v_feat = self.v_conv(v_feat).unsqueeze(-2).expand(b, c, h, w)

        attn = torch.sigmoid(self.gate_conv(h_feat + v_feat))
        return x + x * attn


class AuxSpatialHead(nn.Module):
    """Auxiliary spatial attention head: Conv2d(C, 128, 1) -> ReLU -> Conv2d(128, 1, 1)."""

    def __init__(self, in_channels: int, hidden_channels: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Eva02MangroveModel(nn.Module):
    """Single-Task EVA02-Base-448 + SPM + Active BBox-Guided Spatial Gating model.

    - Backbone: `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` (`num_classes=0`)
    - Extracts `cls_token` (if `num_prefix_tokens > 0`) and reshapes patch tokens
      from `(B, 1024, C)` to `(B, C, 32, 32)` where `C = backbone.num_features = 768`.
    - Passes `(B, C, 32, 32)` through `StripPoolingModule`.
    - For `ripeness`: computes `spatial_logits (B, 1, 32, 32)` via `AuxSpatialHead`
      and performs Active Attention-Weighted Global Pooling:
          `pooled = (feat * attn).sum(dim=(2, 3)) / (attn.sum(dim=(2, 3)) + 1e-6)`
      then concatenates `[cls_token, pooled]` into Classifier Head.
    - For `fruit` and `leaf`: concatenates `[cls_token, GAP(feat)]` into Classifier Head.
    """

    def __init__(
        self,
        task_name: str,
        num_classes: int,
        backbone_name: str = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        if task_name not in ("fruit", "leaf", "ripeness"):
            raise ValueError(f"Invalid task_name '{task_name}'.")

        self.task_name = task_name
        self.use_spatial_gating = task_name == "ripeness"

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        num_features = getattr(self.backbone, "num_features", None)
        if num_features is None:
            raise RuntimeError(f"Backbone '{backbone_name}' does not expose `num_features`.")
        self.embed_dim: int = int(num_features)
        self.num_prefix_tokens: int = int(getattr(self.backbone, "num_prefix_tokens", 1))

        patch_embed = getattr(self.backbone, "patch_embed", None)
        grid_size = getattr(patch_embed, "grid_size", None)
        if grid_size is not None and len(grid_size) == 2:
            self.grid_h, self.grid_w = int(grid_size[0]), int(grid_size[1])
        else:
            self.grid_h, self.grid_w = 32, 32

        self.spm = StripPoolingModule(self.embed_dim)
        self.aux_spatial_head: Optional[AuxSpatialHead] = (
            AuxSpatialHead(in_channels=self.embed_dim, hidden_channels=128)
            if self.use_spatial_gating
            else None
        )

        # Concatenating [cls_token, pooled] when prefix token exists -> 2 * C
        head_in_dim = self.embed_dim * 2 if self.num_prefix_tokens > 0 else self.embed_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(head_in_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(head_in_dim, num_classes),
        )

    def _extract_tokens_and_spatial(
        self, x: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """Run EVA-02 backbone and separate prefix (CLS) token from 2D spatial patch map."""
        tokens = self.backbone.forward_features(x)  # (B, num_prefix + H*W, C)
        if tokens.ndim != 3:
            raise RuntimeError(
                f"Expected 3D token sequence from EVA-02 forward_features, got {tuple(tokens.shape)}"
            )

        b, n_total, c = tokens.shape
        if c != self.embed_dim:
            raise RuntimeError(f"Expected embed_dim={self.embed_dim}, got C={c}")

        if self.num_prefix_tokens > 0:
            cls_token: Optional[torch.Tensor] = tokens[:, 0, :]  # (B, C)
            patch_tokens = tokens[:, self.num_prefix_tokens :, :]  # (B, H*W, C)
        else:
            cls_token = None
            patch_tokens = tokens

        n_patches = patch_tokens.shape[1]
        if n_patches == self.grid_h * self.grid_w:
            h_p, w_p = self.grid_h, self.grid_w
        else:
            side = int(math.isqrt(n_patches))
            if side * side != n_patches:
                raise RuntimeError(
                    f"Cannot reshape {n_patches} patch tokens into a square 2D feature map."
                )
            h_p, w_p = side, side

        spatial_feat = patch_tokens.transpose(1, 2).reshape(b, c, h_p, w_p).contiguous()
        return cls_token, spatial_feat

    def get_param_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float,
    ) -> List[Dict[str, object]]:
        """Return differential learning rate parameter groups (backbone vs SPM/heads)."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_modules: List[nn.Module] = [self.spm, self.classifier]
        if self.aux_spatial_head is not None:
            head_modules.append(self.aux_spatial_head)

        head_params = [
            p
            for module in head_modules
            for p in module.parameters()
            if p.requires_grad
        ]
        return [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        # 1. Extract CLS token (B, 768) & 2D spatial patch map (B, 768, 32, 32)
        cls_token, spatial_feat = self._extract_tokens_and_spatial(x)

        # 2. Strip Pooling Module (SPM): (B, 768, 32, 32)
        feat = self.spm(spatial_feat)

        # 3. Task-specific spatial pooling
        spatial_logits: Optional[torch.Tensor] = None
        if self.use_spatial_gating:
            assert self.aux_spatial_head is not None
            spatial_logits = self.aux_spatial_head(feat)  # (B, 1, 32, 32)
            attn = torch.sigmoid(spatial_logits)
            # Active BBox-Guided Attention-Weighted Global Pooling (fp32 for AMP stability)
            feat_f = feat.float()
            attn_f = attn.float()
            pooled = (feat_f * attn_f).sum(dim=(2, 3)) / (attn_f.sum(dim=(2, 3)) + 1e-6)
            pooled = pooled.to(feat.dtype)
        else:
            # Global Average Pooling for fruit & leaf
            pooled = feat.mean(dim=(2, 3))

        # 4. Fuse CLS token + pooled spatial representation -> Classifier Head
        fused = torch.cat([cls_token, pooled], dim=1) if cls_token is not None else pooled
        logits = self.classifier(fused)

        return {
            "logits": logits,
            "spatial_mask": spatial_logits,
        }
