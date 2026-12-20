"""Lightweight GRU temporal movement prediction model (Branch B, Phase 6).

Input sequence features per timestep (dim=7):
    [cx_norm, cy_norm, w_norm, h_norm, vx_comp_norm, vy_comp_norm, dt_s]

Outputs:
    future_offsets:    (B, horizon, 2) normalized (dx, dy) relative to last center
    approaching_logit: (B, 1) logit predicting whether object is approaching
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RearVisionGRU(nn.Module):
    """2-layer GRU predicting future trajectory offsets and approach probability."""

    def __init__(
        self,
        input_dim: int = 7,
        hidden_dim: int = 64,
        num_layers: int = 2,
        horizon: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.offset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, horizon * 2),
        )
        self.approach_head = nn.Linear(hidden_dim, 1)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on shape (B, T, input_dim)."""
        _, h_n = self.gru(seq)
        feat = h_n[-1]  # last layer hidden state: (B, hidden_dim)
        offsets = self.offset_head(feat).view(-1, self.horizon, 2)
        approach_logit = self.approach_head(feat)
        return offsets, approach_logit

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
