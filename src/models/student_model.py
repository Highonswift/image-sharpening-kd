"""
Lightweight student model for real-time image sharpening.

UNet-style encoder-decoder with depthwise separable convolutions and residual connections.
Target: under 2M parameters.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _depthwise_separable_conv(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
) -> nn.Module:
    """Depthwise separable convolution: depthwise then pointwise."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, 1, bias=True),
    )


class ConvBlock(nn.Module):
    """Depthwise separable conv + BN + ReLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv = _depthwise_separable_conv(in_ch, out_ch, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class EncoderBlock(nn.Module):
    """Encoder block: two convs, residual, stride-2 for downsampling optional."""

    def __init__(self, in_ch: int, out_ch: int, downsample: bool = True):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, out_ch, stride=2 if downsample else 1)
        self.conv2 = ConvBlock(out_ch, out_ch)
        self.downsample = downsample
        self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=2 if downsample else 1) if in_ch != out_ch or downsample else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return out + identity


class DecoderBlock(nn.Module):
    """Decoder block: upsample then conv, with optional skip from encoder."""

    def __init__(self, in_ch: int, out_ch: int, skip_ch: int = 0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
        self.conv1 = ConvBlock(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBlock(out_ch, out_ch)
        self.skip_ch = skip_ch

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None and self.skip_ch > 0:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        return self.conv2(x)


class StudentModel(nn.Module):
    """
    Lightweight UNet-style CNN for image sharpening.

    Encoder-decoder with depthwise separable convolutions and residual connections.
    Designed to stay under 2M parameters for real-time use.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
    ):
        super().__init__()
        self.depth = depth
        # Encoder
        self.stem = ConvBlock(in_channels, base_channels)  # 32
        enc_ch = [base_channels, 64, 128, 256, 512]
        enc_ch = enc_ch[: depth + 1]
        self.encoder = nn.ModuleList()
        for i in range(depth):
            self.encoder.append(
                EncoderBlock(enc_ch[i], enc_ch[i + 1], downsample=True)
            )
        # Decoder
        self.decoder = nn.ModuleList()
        for i in range(depth):
            inc = enc_ch[depth - i]
            sk = enc_ch[depth - 1 - i]
            self.decoder.append(DecoderBlock(inc, enc_ch[max(0, depth - 1 - i)], skip_ch=sk))
        self.final = nn.Conv2d(enc_ch[0], out_channels, 1)
        self._enc_ch = enc_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        h = self.stem(x)
        skips.append(h)
        for block in self.encoder:
            h = block(h)
            skips.append(h)
        # Remove last skip (bottleneck), decode with remaining skips
        skips = skips[:-1]
        for i, block in enumerate(self.decoder):
            skip = skips[-(i + 1)] if i < len(skips) else None
            h = block(h, skip)
        return (torch.sigmoid(self.final(h)) + x).clamp(0.0, 1.0)


def build_student(
    in_channels: int = 3,
    out_channels: int = 3,
    base_channels: int = 32,
    depth: int = 4,
) -> StudentModel:
    """Build student model; depth 4 keeps params under ~2M."""
    return StudentModel(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
    )
