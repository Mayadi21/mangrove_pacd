"""Homoscedastic Uncertainty Weighting Multi-Task Loss."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HomoscedasticMultiTaskLoss(nn.Module):
    """Multi-Task Loss with learnable Homoscedastic Uncertainty Weighting.

    Learns 4 log-variance parameters s_i = log(sigma_i^2):
        - s_0: Task 0 (Fruit Species classification, CrossEntropyLoss)
        - s_1: Task 1 (Leaf Type classification, CrossEntropyLoss)
        - s_2: Task 2 (Ripeness Level classification, CrossEntropyLoss)
        - s_3: Auxiliary Spatial Mask Supervision (BCEWithLogitsLoss)

    For each active loss term in the batch:
        weighted_i = 0.5 * exp(-s_i) * L_i + 0.5 * s_i
    """

    TASK_KEYS = ("fruit", "leaf", "ripeness")

    def __init__(self, log_var_clamp: Tuple[float, float] = (-6.0, 6.0)) -> None:
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.log_var_min, self.log_var_max = log_var_clamp
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        task_ids: torch.Tensor,
        masks: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = labels.device
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        details: Dict[str, float] = {}

        # 3 Classification Tasks (batch-masked by task_id)
        for tid, key in enumerate(self.TASK_KEYS):
            sel = task_ids == tid
            if sel.any():
                logits_t = outputs[key][sel].float()
                targets_t = labels[sel]
                raw_loss = self.ce_loss(logits_t, targets_t)

                s_i = self.log_vars[tid].clamp(self.log_var_min, self.log_var_max)
                weighted = 0.5 * torch.exp(-s_i) * raw_loss + 0.5 * s_i
                total_loss = total_loss + weighted
                details[f"loss_{key}"] = float(raw_loss.detach().item())
            else:
                details[f"loss_{key}"] = 0.0

        # Auxiliary Spatial Supervision Loss (only where has_mask == True)
        if has_mask.any():
            spatial_logits = outputs["spatial_mask"][has_mask].float()  # (B_m, 1, 12, 12) for 384x384
            gt_masks = masks[has_mask].float()                          # (B_m, 1, H_img, W_img)
            # Dynamically resize GT mask to match spatial_logits spatial shape (e.g. 12x12)
            gt_downsampled = F.interpolate(
                gt_masks,
                size=spatial_logits.shape[-2:],
                mode="area",
            ).clamp(0.0, 1.0)

            raw_spatial = self.bce_loss(spatial_logits, gt_downsampled)
            s_spatial = self.log_vars[3].clamp(self.log_var_min, self.log_var_max)
            weighted_spatial = 0.5 * torch.exp(-s_spatial) * raw_spatial + 0.5 * s_spatial
            total_loss = total_loss + weighted_spatial
            details["loss_spatial"] = float(raw_spatial.detach().item())
        else:
            details["loss_spatial"] = 0.0

        details["total_loss"] = float(total_loss.detach().item())
        for idx, name in enumerate(("fruit", "leaf", "ripeness", "spatial")):
            details[f"log_var_{name}"] = float(self.log_vars[idx].detach().item())

        return total_loss, details
