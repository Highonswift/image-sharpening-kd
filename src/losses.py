"""
Knowledge distillation and reconstruction losses for image sharpening.

Total loss = alpha * L1(student, GT) + beta * L2(student, teacher) + gamma * (1 - SSIM).
Configurable weights: alpha, beta, gamma.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ssim_1d(
    x: torch.Tensor,
    y: torch.Tensor,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
) -> torch.Tensor:
    """Simple 1D (single-channel) SSIM for use in SSIM loss."""
    mu_x = F.avg_pool2d(x, 3, stride=1, padding=1)
    mu_y = F.avg_pool2d(y, 3, stride=1, padding=1)
    sigma_x_sq = F.avg_pool2d(x * x, 3, stride=1, padding=1) - mu_x * mu_x
    sigma_y_sq = F.avg_pool2d(y * y, 3, stride=1, padding=1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, stride=1, padding=1) - mu_x * mu_y
    ssim = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2) / (
        (mu_x**2 + mu_y**2 + C1) * (sigma_x_sq + sigma_y_sq + C2)
    )
    return ssim.mean(dim=(1, 2, 3))


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    SSIM loss = 1 - mean(SSIM). Pred and target (B, C, H, W) in [0, 1].
    """
    B, C, H, W = pred.shape
    ssims = []
    for c in range(C):
        ssims.append(_ssim_1d(pred[:, c : c + 1], target[:, c : c + 1]))
    ssim = torch.stack(ssims, dim=0).mean(dim=0)
    return (1.0 - ssim).mean()


class DistillationLoss(nn.Module):
    """
    Combined loss for knowledge distillation:

        L = alpha * L1(pred, gt) + beta * L2(pred, teacher) + gamma * (1 - SSIM(pred, gt))

    Weights alpha, beta, gamma are configurable.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.5,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        teacher_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            pred: Student output (B, C, H, W).
            gt: Ground truth (B, C, H, W).
            teacher_out: Teacher output (B, C, H, W). If None, KD term is skipped.
        """
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        # Pixel loss (L1)
        loss = loss + self.alpha * F.l1_loss(pred, gt)
        # KD loss (L2 between student and teacher)
        if teacher_out is not None:
            loss = loss + self.beta * F.mse_loss(pred, teacher_out)
        # SSIM loss component
        loss = loss + self.gamma * ssim_loss(pred, gt)
        return loss
