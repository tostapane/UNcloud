"""Radar-guided residual U-Net used by :mod:`train`.

The model operates on the normalised SEN12MS-CR tensors.  Its input is the
cloudy optical image followed by the two radar channels and its outputs are a
13-band residual correction and one cloud logit per pixel.  The reconstruction
itself is formed by ``train.forward_pass`` as ``cloudy + correction``.

The final correction layer is zero-initialised deliberately: before training,
the model is therefore an identity reconstruction and only the auxiliary
cloud head has a non-zero initial prediction.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    """Return a GroupNorm group count that divides ``channels``."""

    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    """Two pre-activation convolutions with an identity skip connection."""

    def __init__(self, channels: int, groups: int | None = None):
        super().__init__()
        groups = _group_count(channels) if groups is None else groups
        if channels % groups:
            raise ValueError("GroupNorm groups must divide the channel count")
        self.norm1 = nn.GroupNorm(groups, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + residual


class SelfAttention2d(nn.Module):
    """Multi-head spatial self-attention for a small feature map."""

    def __init__(self, channels: int, heads: int = 8):
        super().__init__()
        if channels % heads:
            raise ValueError("attention channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        residual = x
        qkv = self.qkv(self.norm(x)).reshape(batch, 3, self.heads,
                                             self.head_dim, height * width)
        query, key, value = qkv.unbind(1)
        # [B, heads, tokens, dim] @ [B, heads, dim, tokens].  At the
        # prescribed 16x16 bottleneck this is small, while remaining usable
        # for other divisible-by-16 input sizes.
        query = query.transpose(-2, -1)
        attention = torch.softmax(
            torch.matmul(query, key) * (self.head_dim ** -0.5), dim=-1
        )
        value = value.transpose(-2, -1)
        output = torch.matmul(attention, value)
        output = output.transpose(-2, -1).reshape(batch, channels, height, width)
        return residual + self.proj(output)


class UNet(nn.Module):
    """Radar-guided residual U-Net for 256x256 SEN12MS-CR patches.

    Parameters are keyword-configurable so small smoke-test variants can be
    constructed without changing the checkpoint interface.  The defaults are
    the architecture used for run 1 (about 11.4M parameters).
    """

    def __init__(
        self,
        in_channels: int = 15,
        out_channels: int = 13,
        widths: Sequence[int] = (32, 64, 128, 256, 256),
        encoder_blocks: Sequence[int] = (1, 1, 2, 2, 2),
        attention_heads: int = 8,
    ):
        super().__init__()
        if len(widths) != 5 or len(encoder_blocks) != 5:
            raise ValueError("UNet requires five resolution levels")
        if any(width <= 0 for width in widths):
            raise ValueError("UNet widths must be positive")

        widths = tuple(int(width) for width in widths)
        encoder_blocks = tuple(int(count) for count in encoder_blocks)
        if any(count < 1 for count in encoder_blocks):
            raise ValueError("each encoder level needs at least one block")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.widths = widths
        self.stem = nn.Conv2d(in_channels, widths[0], kernel_size=3, padding=1)

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level, (width, count) in enumerate(zip(widths, encoder_blocks)):
            self.encoders.append(nn.Sequential(*(ResidualBlock(width) for _ in range(count))))
            if level < len(widths) - 1:
                self.downsamples.append(
                    nn.Conv2d(width, widths[level + 1], kernel_size=3, stride=2, padding=1)
                )

        if widths[-1] % attention_heads:
            raise ValueError("bottleneck width must be divisible by attention_heads")
        self.attention = SelfAttention2d(widths[-1], attention_heads)

        # Decoder levels correspond to 32, 64, 128, and 256 pixels.  The
        # 32/64 levels use two blocks; the final two levels use one each.
        decoder_blocks = (2, 2, 1, 1)
        self.upsamples = nn.ModuleList()
        self.decoder_fusions = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(len(widths) - 2, -1, -1):
            width = widths[level]
            self.upsamples.append(nn.Conv2d(widths[level + 1], width, kernel_size=1))
            self.decoder_fusions.append(nn.Conv2d(width * 2, width, kernel_size=3, padding=1))
            self.decoders.append(
                nn.Sequential(*(ResidualBlock(width) for _ in range(decoder_blocks[len(self.decoders)])))
            )

        self.correction_head = nn.Conv2d(widths[0], out_channels, kernel_size=3, padding=1)
        self.cloud_head = nn.Conv2d(widths[0], 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"expected a 4D NCHW tensor, got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x.shape[1]}")
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError("height and width must be divisible by 16")

        skips = []
        x = self.stem(x)
        for level, encoder in enumerate(self.encoders):
            x = encoder(x)
            skips.append(x)
            if level < len(self.downsamples):
                x = self.downsamples[level](x)
        x = self.attention(x)

        for upsample, fusion, decoder, skip in zip(
            self.upsamples, self.decoder_fusions, self.decoders, reversed(skips[:-1])
        ):
            x = upsample(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = decoder(fusion(torch.cat((x, skip), dim=1)))

        return self.correction_head(x), self.cloud_head(x)


__all__ = ["ResidualBlock", "SelfAttention2d", "UNet"]
