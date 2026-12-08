"""Fungsi loss per task untuk model Single-Task EVA02-Base-448."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss dengan bobot kelas opsional untuk menangani imbalance."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Hitung dalam FP32 agar stabil saat AMP aktif
        logits_f = logits.float()
        ce_loss = F.cross_entropy(logits_f, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.weight is not None:
            alpha_t = self.weight.to(logits_f.device)[targets]
            focal = alpha_t * focal

        return focal.mean()


class SoftDiceLoss(nn.Module):
    """Soft Dice Loss antara logit spasial biner dan mask foreground target."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()

        dims = (1, 2, 3)
        intersection = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.eps) / (denom + self.eps)
        return (1.0 - dice).mean()


class RipenessJointLoss(nn.Module):
    """Loss gabungan ripeness: FocalLoss + 0.25 * (BCEWithLogitsLoss + SoftDiceLoss)."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
        aux_spatial_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.focal = FocalLoss(gamma=gamma, weight=class_weights)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss()
        self.aux_spatial_weight = aux_spatial_weight

    def forward(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        labels: torch.Tensor,
        masks: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        assert logits is not None
        cls_loss = self.focal(logits, labels)

        spatial_loss = torch.zeros((), dtype=torch.float32, device=labels.device)
        bce_val = 0.0
        dice_val = 0.0

        # Hitung auxiliary spatial loss hanya pada sampel yang punya mask XML valid
        spatial_logits = outputs.get("spatial_mask")
        if spatial_logits is not None and has_mask.any():
            active_logits = spatial_logits[has_mask].float()
            active_masks = masks[has_mask].float()
            if active_masks.shape[-2:] != active_logits.shape[-2:]:
                active_masks = F.interpolate(
                    active_masks,
                    size=active_logits.shape[-2:],
                    mode="area",
                ).clamp(0.0, 1.0)

            bce = self.bce(active_logits, active_masks)
            dice = self.dice(active_logits, active_masks)
            spatial_loss = bce + dice
            bce_val = float(bce.detach().item())
            dice_val = float(dice.detach().item())

        total_loss = cls_loss + self.aux_spatial_weight * spatial_loss
        details = {
            "total_loss": float(total_loss.detach().item()),
            "cls_loss": float(cls_loss.detach().item()),
            "spatial_loss": float(spatial_loss.detach().item()),
            "bce_loss": bce_val,
            "dice_loss": dice_val,
        }
        return total_loss, details


class StandardTaskLoss(nn.Module):
    """CrossEntropyLoss dengan label smoothing untuk task `fruit` dan `leaf`."""

    def __init__(self, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        outputs: Dict[str, Optional[torch.Tensor]],
        labels: torch.Tensor,
        masks: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        assert logits is not None
        loss = self.ce(logits.float(), labels)
        val = float(loss.detach().item())
        return loss, {
            "total_loss": val,
            "cls_loss": val,
            "spatial_loss": 0.0,
            "bce_loss": 0.0,
            "dice_loss": 0.0,
        }


def build_task_criterion(
    task_name: str,
    label_smoothing: float = 0.05,
    focal_gamma: float = 2.0,
    aux_spatial_weight: float = 0.25,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Factory untuk memilih modul loss yang sesuai dengan task."""
    if task_name == "ripeness":
        return RipenessJointLoss(
            gamma=focal_gamma,
            class_weights=class_weights,
            aux_spatial_weight=aux_spatial_weight,
        )
    return StandardTaskLoss(label_smoothing=label_smoothing)
