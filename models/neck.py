"""Lightweight bi-directional FPN / PAN neck for RearVisionNet-S."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import ConvBNAct, DWSep3x3


class RearVisionNeck(nn.Module):
    """Fuses (C3, C4, C5) into uniform-channel (P3, P4, P5) feature maps."""

    def __init__(self, fpn_channels: int = 96) -> None:
        super().__init__()
        c = fpn_channels
        # Lateral 1x1 projections
        self.lat_c3 = ConvBNAct(96, c, kernel_size=1, stride=1, padding=0)
        self.lat_c4 = ConvBNAct(160, c, kernel_size=1, stride=1, padding=0)
        self.lat_c5 = ConvBNAct(256, c, kernel_size=1, stride=1, padding=0)

        # Top-down fusion
        self.td_p4 = DWSep3x3(c, c, stride=1)
        self.td_p3 = DWSep3x3(c, c, stride=1)

        # Bottom-up PAN augmentation
        self.down_p3 = DWSep3x3(c, c, stride=2)
        self.bu_p4 = DWSep3x3(c, c, stride=1)
        self.down_p4 = DWSep3x3(c, c, stride=2)
        self.bu_p5 = DWSep3x3(c, c, stride=1)

    def forward(
        self,
        c3: torch.Tensor,
        c4: torch.Tensor,
        c5: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l3 = self.lat_c3(c3)
        l4 = self.lat_c4(c4)
        l5 = self.lat_c5(c5)

        # Top-down path
        p4_td = self.td_p4(l4 + F.interpolate(l5, size=l4.shape[-2:], mode="nearest"))
        p3_out = self.td_p3(l3 + F.interpolate(p4_td, size=l3.shape[-2:], mode="nearest"))

        # Bottom-up path
        p4_out = self.bu_p4(p4_td + self.down_p3(p3_out))
        p5_out = self.bu_p5(l5 + self.down_p4(p4_out))
        return p3_out, p4_out, p5_out
