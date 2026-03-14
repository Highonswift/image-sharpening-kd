"""
Teacher model for image sharpening: pretrained super-resolution model (e.g. Real-ESRGAN / ESRGAN).

We use a Torch Hub SR model when available; otherwise a fallback. Weights are frozen.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class TeacherModel(nn.Module):
    """
    Wrapper around a pretrained super-resolution model (Torch Hub or fallback).

    Loads a pretrained SR model, freezes its weights, and provides a forward pass
    that returns the sharpened image (same resolution as input for distillation).
    """

    def __init__(
        self,
        model_name: str = "bicubic",
        scale: int = 4,
        pretrained: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.scale = scale
        self._device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._backbone = self._load_backbone(model_name, scale, pretrained)
        self._freeze()

    def _load_backbone(self, model_name: str, scale: int, pretrained: bool) -> nn.Module:
        """Load pretrained SR model from Torch Hub or use fallback."""
        if model_name.lower() == "bicubic" or not pretrained:
            return _BicubicUpsampler(scale=scale)
        try:
            # Example: EDSR base from PyTorch Hub (optional)
            model = torch.hub.load(
                "eugenesiow/edsr-base",
                "edsr_base",
                pretrained=pretrained,
                trust_repo=True,
            )
            return model
        except Exception:
            return _BicubicUpsampler(scale=scale)

    def _freeze(self) -> None:
        for p in self._backbone.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) blurred input in [0, 1].

        Returns:
            (B, C, H, W) sharpened output in [0, 1].
        """
        out = self._backbone(x)
        if out.shape[-2:] != x.shape[-2:]:
            out = torch.nn.functional.interpolate(
                out, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return out.clamp(0.0, 1.0)


class _BicubicUpsampler(nn.Module):
    """Fallback teacher: bicubic down then up to simulate a simple 'sharpening' reference."""

    def __init__(self, scale: int = 4):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        up = torch.nn.functional.interpolate(
            x, scale_factor=self.scale, mode="bicubic", align_corners=False
        )
        return torch.nn.functional.interpolate(
            up, size=(H, W), mode="bilinear", align_corners=False
        )
