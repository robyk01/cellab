"""PyTorch Datasets reading the CelLab DATASET_CONTRACT.md format."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .contract import validate_dataset

SPLIT_MAP = {"train": 0, "val": 1, "test": 2}


class NextStepDataset(Dataset):
    """
    Produces (X, Y) pairs for next-step (step_delta=1) or multi-step (step_delta=k)
    grid prediction: G_t -> G_{t + step_delta}.

    Returns:
        X: float32 tensor of shape (num_states, H, W) — one-hot encoded G_t
        Y: int64 tensor of shape (H, W) — target state indices G_{t + step_delta}
    """

    def __init__(
        self,
        folder: Union[str, Path],
        split: str = "train",
        step_delta: int = 1,
    ) -> None:
        if split not in SPLIT_MAP:
            raise ValueError(f"split must be one of {list(SPLIT_MAP)}, got '{split}'")
        if step_delta < 1:
            raise ValueError(f"step_delta must be >= 1, got {step_delta}")

        self.folder = Path(folder)
        self.meta = validate_dataset(self.folder)
        self.num_states = int(self.meta["num_states"])
        self.height = int(self.meta["height"])
        self.width = int(self.meta["width"])
        self.boundary_mode = str(self.meta["boundary_mode"])
        self.step_delta = step_delta

        data = np.load(self.folder / "dataset.npz")
        split_code = SPLIT_MAP[split]
        ep_mask = data["split"] == split_code

        # (E_split, T + 1, H, W)
        ep_grids = data["grids"][ep_mask]
        T_plus_1 = ep_grids.shape[1]
        if step_delta >= T_plus_1:
            raise ValueError(f"step_delta={step_delta} too large for episode length {T_plus_1}")

        # Build all valid (G_t, G_{t + step_delta}) pairs across episodes in this split
        x_grids = ep_grids[:, :-step_delta]  # (E_split, T + 1 - delta, H, W)
        y_grids = ep_grids[:, step_delta:]   # (E_split, T + 1 - delta, H, W)

        self.x_raw = torch.from_numpy(x_grids.reshape(-1, self.height, self.width).copy()).long()
        self.y_raw = torch.from_numpy(y_grids.reshape(-1, self.height, self.width).copy()).long()

    def __len__(self) -> int:
        return int(self.x_raw.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # One-hot encode (H, W) -> (num_states, H, W) float32
        x = F.one_hot(self.x_raw[idx], num_classes=self.num_states).permute(2, 0, 1).float()
        y = self.y_raw[idx]
        return x, y


class EpisodeFateDataset(Dataset):
    """
    Produces (X_0, targets) per episode for global CelLab questions (Q2, Q4, Q5):
      - has_cycle:   0/1 (Q5)
      - is_stable:   0/1 (Q2)
      - final_frac:  float32 (num_states,) fraction of cells in each state at step T (Q4)
    """

    def __init__(self, folder: Union[str, Path], split: str = "train") -> None:
        if split not in SPLIT_MAP:
            raise ValueError(f"split must be one of {list(SPLIT_MAP)}, got '{split}'")

        self.folder = Path(folder)
        self.meta = validate_dataset(self.folder)
        self.num_states = int(self.meta["num_states"])
        self.height = int(self.meta["height"])
        self.width = int(self.meta["width"])
        self.boundary_mode = str(self.meta["boundary_mode"])

        data = np.load(self.folder / "dataset.npz")
        ep_mask = data["split"] == SPLIT_MAP[split]

        self.g0 = torch.from_numpy(data["grids"][ep_mask, 0].copy()).long()
        self.has_cycle = torch.from_numpy(data["has_cycle"][ep_mask].copy()).long()
        self.is_stable = torch.from_numpy((data["stable_step"][ep_mask] >= 0).astype(np.int64))
        total_cells = float(self.height * self.width)
        self.final_frac = torch.from_numpy(
            data["state_counts"][ep_mask, -1].astype(np.float32) / total_cells
        )

    def __len__(self) -> int:
        return int(self.g0.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = F.one_hot(self.g0[idx], num_classes=self.num_states).permute(2, 0, 1).float()
        targets = {
            "has_cycle": self.has_cycle[idx],
            "is_stable": self.is_stable[idx],
            "final_frac": self.final_frac[idx],
        }
        return x, targets
