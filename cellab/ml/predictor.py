"""
Lightweight inference wrapper for CelLab's trained CNN models (`CellularCNN` and `FateCNN`).
Used by the desktop GUI (`cellab/gui/main_window.py`) to:
  1. Step the world forward using the trained `CellularCNN` (comparing NN vs. symbolic rules).
  2. Predict global answers to Q2 (stability), Q4 (cell counts), and Q5 (cycles)
     from the current grid in a single forward pass without running a simulation loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .models import CellularCNN, FateCNN


@dataclass
class FatePrediction:
    cycle_prob: float
    stable_prob: float
    predicted_counts: List[int]
    predicted_fracs: List[float]


class NeuralPredictor:
    """Loads and caches local `.pt` CNN checkpoints for fast GUI inference."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device("cpu")  # Single-grid inference is <1 ms on CPU
        self._step_models: Dict[str, CellularCNN] = {}
        self._fate_models: Dict[str, FateCNN] = {}

    def has_step_model(self, game_key: str) -> bool:
        return (self.checkpoint_dir / f"{game_key}_cnn_d1.pt").exists()

    def has_fate_model(self, game_key: str) -> bool:
        return (self.checkpoint_dir / f"{game_key}_fate_cnn.pt").exists()

    def _load_step_model(self, game_key: str) -> Optional[CellularCNN]:
        if game_key in self._step_models:
            return self._step_models[game_key]
        path = self.checkpoint_dir / f"{game_key}_cnn_d1.pt"
        if not path.exists():
            return None

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        meta = ckpt["meta"]
        model = CellularCNN(
            num_states=int(meta["num_states"]),
            hidden_channels=32,
            boundary_mode=str(meta.get("boundary_mode", "toroidal")),
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._step_models[game_key] = model
        return model

    def _load_fate_model(self, game_key: str) -> Optional[FateCNN]:
        if game_key in self._fate_models:
            return self._fate_models[game_key]
        path = self.checkpoint_dir / f"{game_key}_fate_cnn.pt"
        if not path.exists():
            return None

        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        meta = ckpt["meta"]
        model = FateCNN(
            num_states=int(meta["num_states"]),
            hidden_channels=32,
            boundary_mode=str(meta.get("boundary_mode", "toroidal")),
        ).to(self.device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._fate_models[game_key] = model
        return model

    @staticmethod
    def _encode_grid(cells: List[List[int]], num_states: int) -> torch.Tensor:
        t = torch.tensor(cells, dtype=torch.long)  # (H, W)
        return F.one_hot(t, num_classes=num_states).permute(2, 0, 1).unsqueeze(0).float()

    @torch.no_grad()
    def step_grid(self, game_key: str, cells: List[List[int]], num_states: int) -> List[List[int]]:
        """Predicts the next generation G_{t+1} using `CellularCNN`."""
        model = self._load_step_model(game_key)
        if model is None:
            raise FileNotFoundError(f"No CellularCNN checkpoint found for '{game_key}' in {self.checkpoint_dir}")
        x = self._encode_grid(cells, num_states).to(self.device)
        pred = model(x).argmax(dim=1).squeeze(0).cpu().tolist()
        return pred

    @torch.no_grad()
    def predict_fate(self, game_key: str, cells: List[List[int]], num_states: int) -> FatePrediction:
        """Predicts Q2 (stability), Q4 (cell counts), and Q5 (cycle) from the current grid."""
        model = self._load_fate_model(game_key)
        if model is None:
            raise FileNotFoundError(f"No FateCNN checkpoint found for '{game_key}' in {self.checkpoint_dir}")
        x = self._encode_grid(cells, num_states).to(self.device)
        out = model(x)

        cycle_probs = F.softmax(out["has_cycle"], dim=-1).squeeze(0)
        stable_probs = F.softmax(out["is_stable"], dim=-1).squeeze(0)
        fracs = out["final_frac"].squeeze(0).cpu().tolist()

        total_cells = len(cells) * len(cells[0]) if cells else 0
        counts = [int(round(f * total_cells)) for f in fracs]

        return FatePrediction(
            cycle_prob=float(cycle_probs[1].item()),
            stable_prob=float(stable_probs[1].item()),
            predicted_counts=counts,
            predicted_fracs=[float(f) for f in fracs],
        )
