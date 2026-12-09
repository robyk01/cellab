"""Neural network architectures for CelLab Deliverable 3 (`FateCNN` vs. `FateMLP`)."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def _padding_mode(boundary_mode: str) -> str:
    return "circular" if boundary_mode == "toroidal" else "zeros"


class FateCNN(nn.Module):
    """
    Multi-task CNN predicting global episode properties from initial grid G_0
    in a single forward pass (0 simulation steps):
      - has_cycle  (Q5, 2-class logits)
      - is_stable  (Q2, 2-class logits)
      - final_frac (Q4, predicted state fractions summing to 1.0)

    Uses global avg + max pooling, so it is size-invariant (e.g., trained on
    16x16 grids and applied zero-shot to the GUI's 40x40 canvas).
    """

    def __init__(
        self,
        num_states: int,
        hidden_channels: int = 32,
        boundary_mode: str = "toroidal",
    ) -> None:
        super().__init__()
        pad_mode = _padding_mode(boundary_mode)
        c2 = hidden_channels * 2
        self.conv = nn.Sequential(
            nn.Conv2d(num_states, hidden_channels, kernel_size=3, padding=1, padding_mode=pad_mode),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, c2, kernel_size=3, padding=1, padding_mode=pad_mode),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, padding_mode=pad_mode),
            nn.ReLU(inplace=True),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        feat_dim = c2 * 2
        self.cycle_head = nn.Linear(feat_dim, 2)
        self.stable_head = nn.Linear(feat_dim, 2)
        self.count_head = nn.Linear(feat_dim, num_states)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.conv(x)
        feat = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        count_logits = self.count_head(feat)
        return {
            "has_cycle": self.cycle_head(feat),
            "is_stable": self.stable_head(feat),
            "count_logits": count_logits,
            "final_frac": torch.softmax(count_logits, dim=-1),
        }


class FateMLP(nn.Module):
    """
    Flattened MLP baseline for global episode prediction (Q2, Q4, Q5) from G_0.
    Fixed to the training grid dimensions (height x width).
    """

    def __init__(
        self,
        num_states: int,
        height: int,
        width: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        flat_dim = num_states * height * width
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
        )
        feat_dim = hidden_dim // 2
        self.cycle_head = nn.Linear(feat_dim, 2)
        self.stable_head = nn.Linear(feat_dim, 2)
        self.count_head = nn.Linear(feat_dim, num_states)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.encoder(x)
        count_logits = self.count_head(feat)
        return {
            "has_cycle": self.cycle_head(feat),
            "is_stable": self.stable_head(feat),
            "count_logits": count_logits,
            "final_frac": torch.softmax(count_logits, dim=-1),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
