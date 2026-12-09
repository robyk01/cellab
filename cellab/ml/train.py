"""
Training and comparison runner for CelLab Deliverable 3 (CNN vs. MLP).

Example:
    python -m cellab.ml.train --data data_dev/game_of_life --model both --epochs 25
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import NextStepDataset, SPLIT_MAP
from .models import CellularCNN, CellularMLP, count_parameters


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_next_step(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_cells = 0
    correct_cells = 0
    total_grids = 0
    exact_grids = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        preds = logits.argmax(dim=1)  # (B, H, W)
        matches = preds == y

        batch_size = y.shape[0]
        total_loss += float(loss.item()) * batch_size
        correct_cells += int(matches.sum().item())
        total_cells += int(matches.numel())
        exact_grids += int(matches.view(batch_size, -1).all(dim=1).sum().item())
        total_grids += batch_size

    return {
        "loss": total_loss / max(total_grids, 1),
        "cell_acc": 100.0 * correct_cells / max(total_cells, 1),
        "exact_grid_acc": 100.0 * exact_grids / max(total_grids, 1),
    }


@torch.no_grad()
def evaluate_rollout(
    model: nn.Module,
    folder: Path,
    num_states: int,
    device: torch.device,
    rollout_steps: int = 5,
    split: str = "test",
) -> Dict[int, float]:
    """
    Tests iterative multi-step rollout (Q1: G_0 -> G_1_hat -> ... -> G_k_hat)
    by feeding the model's own predictions back as input.
    Returns {step: cell_accuracy_percent}.
    """
    model.eval()
    data = np.load(folder / "dataset.npz")
    ep_grids = data["grids"][data["split"] == SPLIT_MAP[split]]
    steps = min(rollout_steps, ep_grids.shape[1] - 1)

    cur = torch.from_numpy(ep_grids[:, 0].copy()).long().to(device)
    acc_by_step: Dict[int, float] = {}

    for t in range(1, steps + 1):
        x = F.one_hot(cur, num_classes=num_states).permute(0, 3, 1, 2).float()
        logits = model(x)
        cur = logits.argmax(dim=1)
        gt = torch.from_numpy(ep_grids[:, t].copy()).long().to(device)
        acc_by_step[t] = 100.0 * float((cur == gt).float().mean().item())

    return acc_by_step


def train_model(
    model_type: str,
    data_dir: Path,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-3,
    step_delta: int = 1,
    save_dir: Path = Path("checkpoints"),
) -> Tuple[nn.Module, Dict[str, float], Dict[int, float]]:
    device = get_device()
    train_ds = NextStepDataset(data_dir, split="train", step_delta=step_delta)
    val_ds = NextStepDataset(data_dir, split="val", step_delta=step_delta)
    test_ds = NextStepDataset(data_dir, split="test", step_delta=step_delta)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    if model_type == "cnn":
        model: nn.Module = CellularCNN(
            num_states=train_ds.num_states,
            hidden_channels=32,
            boundary_mode=train_ds.boundary_mode,
            num_spatial_layers=1 if step_delta == 1 else 3,
        )
    elif model_type == "mlp":
        model = CellularMLP(
            num_states=train_ds.num_states,
            height=train_ds.height,
            width=train_ds.width,
            hidden_dim=256,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_params = count_parameters(model)
    print(f"\n[{model_type.upper()}] Automaton={train_ds.meta['automaton']} | "
          f"Params={n_params:,} | Device={device} | Train pairs={len(train_ds)}")

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate_next_step(model, val_loader, criterion, device)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"cell_acc={val_metrics['cell_acc']:.2f}% | "
                f"exact_grid={val_metrics['exact_grid_acc']:.2f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_next_step(model, test_loader, criterion, device)
    rollout = (
        evaluate_rollout(model, data_dir, train_ds.num_states, device, rollout_steps=5)
        if step_delta == 1
        else {}
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{train_ds.meta['automaton']}_{model_type}_d{step_delta}.pt"
    torch.save(
        {
            "model_type": model_type,
            "state_dict": model.state_dict(),
            "meta": train_ds.meta,
            "step_delta": step_delta,
            "test_metrics": test_metrics,
        },
        ckpt_path,
    )

    print(
        f"  --> TEST [{model_type.upper()}]: "
        f"cell_acc={test_metrics['cell_acc']:.2f}% | "
        f"exact_grid={test_metrics['exact_grid_acc']:.2f}% | "
        f"saved={ckpt_path}"
    )
    if rollout:
        rollout_str = ", ".join(f"t+{k}:{v:.1f}%" for k, v in rollout.items())
        print(f"  --> 5-step rollout cell_acc: {rollout_str}")

    return model, test_metrics, rollout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CellularCNN and/or CellularMLP.")
    parser.add_argument("--data", type=Path, default=Path("data_dev/game_of_life"))
    parser.add_argument("--model", choices=["cnn", "mlp", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--step-delta", type=int, default=1)
    args = parser.parse_args()

    models_to_run = ["cnn", "mlp"] if args.model == "both" else [args.model]
    for m in models_to_run:
        train_model(
            model_type=m,
            data_dir=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            step_delta=args.step_delta,
        )
