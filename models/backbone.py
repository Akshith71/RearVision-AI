"""RearVisionNet-S lightweight backbone (random initialization only).

Building blocks:
- ConvBNAct: Conv2d (no bias) + BatchNorm2d + SiLU
- DWSep3x3: Depthwise 3x3 + BN + SiLU -> Pointwise 1x1 + BN + SiLU
- IRB: Inverted Residual Block (MobileNetV2-style with optional residual)
- SPPF: Spatial Pyramid Pooling - Fast
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + SiLU block."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            c_in,
            c_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c_out)
        self.act: nn.Module = nn.SiLU(inplace=True) if activation else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWSep3x3(nn.Module):
    """Depthwise-separable 3x3 convolution block."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = ConvBNAct(c_in, c_in, kernel_size=3, stride=stride, groups=c_in, activation=True)
        self.pw = ConvBNAct(c_in, c_out, kernel_size=1, stride=1, padding=0, activation=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class IRB(nn.Module):
    """Inverted Residual Block with expansion ratio `expansion`."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        expansion: int = 2,
        stride: int = 1,
    ) -> None:
        super().__init__()
        c_mid = c_in * expansion
        self.use_residual = stride == 1 and c_in == c_out
        layers: list[nn.Module] = []
        if expansion != 1:
            layers.append(ConvBNAct(c_in, c_mid, kernel_size=1, stride=1, padding=0, activation=True))
        layers.append(ConvBNAct(c_mid, c_mid, kernel_size=3, stride=stride, groups=c_mid, activation=True))
        layers.append(ConvBNAct(c_mid, c_out, kernel_size=1, stride=1, padding=0, activation=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + out
        return out


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (3 serial 5x5 max-pools)."""

    def __init__(self, c_in: int, c_out: int, pool_kernel: int = 5) -> None:
        super().__init__()
        c_mid = c_in // 2
        self.reduce = ConvBNAct(c_in, c_mid, kernel_size=1, stride=1, padding=0, activation=True)
        self.pool = nn.MaxPool2d(kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2)
        self.fuse = ConvBNAct(c_mid * 4, c_out, kernel_size=1, stride=1, padding=0, activation=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.reduce(x)
        p1 = self.pool(y)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.fuse(torch.cat([y, p1, p2, p3], dim=1))


class RearVisionBackbone(nn.Module):
    """Lightweight multi-scale backbone producing (C3, C4, C5) at strides (8, 16, 32)."""

    def __init__(self) -> None:
        super().__init__()
        # Stem: 320 -> 160 -> 80
        self.stem_conv1 = ConvBNAct(3, 32, kernel_size=3, stride=2)
        self.stem_dwsep2 = DWSep3x3(32, 64, stride=2)

        # Stage 2 (P3/C3): 80 -> 40
        self.stage2 = nn.Sequential(
            IRB(64, 96, expansion=2, stride=2),
            IRB(96, 96, expansion=2, stride=1),
            IRB(96, 96, expansion=2, stride=1),
        )

        # Stage 3 (P4/C4): 40 -> 20
        self.stage3 = nn.Sequential(
            IRB(96, 160, expansion=3, stride=2),
            IRB(160, 160, expansion=2, stride=1),
            IRB(160, 160, expansion=2, stride=1),
        )

        # Stage 4 (P5/C5): 20 -> 10
        self.stage4 = nn.Sequential(
            IRB(160, 256, expansion=2, stride=2),
            IRB(256, 256, expansion=2, stride=1),
            SPPF(256, 256),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem_conv1(x)
        x = self.stem_dwsep2(x)
        c3 = self.stage2(x)   # (B, 96, H/8, W/8)
        c4 = self.stage3(c3)  # (B, 160, H/16, W/16)
        c5 = self.stage4(c4)  # (B, 256, H/32, W/32)
        return c3, c4, c5
