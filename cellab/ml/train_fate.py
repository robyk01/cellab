"""
Multi-task training & comparison for global CelLab questions (Q2, Q4, Q5)
predicted directly from initial grid G_0 without running simulation steps:
  - Q2: is_stable  (binary classification)
  - Q4: final_frac (cell population regression -> MAE in cells)
  - Q5: has_cycle  (binary classification)

Example:
    python -m cellab.ml.train_fate --data data/game_of_life --model both --epochs 50
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .dataset import EpisodeFateDataset
from .models import FateCNN, FateMLP, count_parameters


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _compute_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weights for binary classification to prevent majority-class collapse."""
    counts = torch.bincount(labels, minlength=2).float()
    if (counts == 0).any():
        return torch.ones(2, dtype=torch.float32)
    weights = counts.sum() / (2.0 * counts)
    return weights.clamp(max=5.0)


@torch.no_grad()
def evaluate_fate(
    model: nn.Module,
    loader: DataLoader,
    cycle_crit: nn.Module,
    stable_crit: nn.Module,
    count_crit: nn.Module,
    num_cells: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0

    cyc_preds, cyc_true = [], []
    stb_preds, stb_true = [], []
    frac_preds, frac_true = [], []

    for x, targets in loader:
        x = x.to(device)
        y_cyc = targets["has_cycle"].to(device)
        y_stb = targets["is_stable"].to(device)
        y_cnt = targets["final_frac"].to(device)

        out = model(x)
        count_loss = -(y_cnt * F.log_softmax(out["count_logits"], dim=-1)).sum(dim=-1).mean()
        loss = (
            cycle_crit(out["has_cycle"], y_cyc)
            + stable_crit(out["is_stable"], y_stb)
            + 5.0 * count_loss
        )

        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        total_n += bs

        cyc_preds.append(out["has_cycle"].argmax(dim=1).cpu().numpy())
        cyc_true.append(y_cyc.cpu().numpy())
        stb_preds.append(out["is_stable"].argmax(dim=1).cpu().numpy())
        stb_true.append(y_stb.cpu().numpy())
        frac_preds.append(out["final_frac"].cpu().numpy())
        frac_true.append(y_cnt.cpu().numpy())

    yc_p = np.concatenate(cyc_preds)
    yc_t = np.concatenate(cyc_true)
    ys_p = np.concatenate(stb_preds)
    ys_t = np.concatenate(stb_true)
    yf_p = np.concatenate(frac_preds)
    yf_t = np.concatenate(frac_true)

    # MAE in cells for active state (state 1) and overall mean across states
    cell_mae_all = float(np.abs(yf_p - yf_t).mean() * num_cells)
    cell_mae_s1 = float(np.abs(yf_p[:, 1] - yf_t[:, 1]).mean() * num_cells)

    return {
        "loss": total_loss / max(total_n, 1),
        "cycle_acc": 100.0 * float((yc_p == yc_t).mean()),
        "cycle_f1": 100.0 * float(f1_score(yc_t, yc_p, zero_division=0)),
        "stable_acc": 100.0 * float((ys_p == ys_t).mean()),
        "stable_f1": 100.0 * float(f1_score(ys_t, ys_p, zero_division=0)),
        "count_mae_cells": cell_mae_s1,
        "count_mae_all": cell_mae_all,
    }


def train_fate_model(
    model_type: str,
    data_dir: Path,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 2e-3,
    save_dir: Path = Path("checkpoints"),
) -> Tuple[nn.Module, Dict[str, float]]:
    device = get_device()
    train_ds = EpisodeFateDataset(data_dir, split="train")
    val_ds = EpisodeFateDataset(data_dir, split="val")
    test_ds = EpisodeFateDataset(data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    num_cells = train_ds.height * train_ds.width

    if model_type == "cnn":
        model: nn.Module = FateCNN(
            num_states=train_ds.num_states,
            hidden_channels=32,
            boundary_mode=train_ds.boundary_mode,
        )
    elif model_type == "mlp":
        model = FateMLP(
            num_states=train_ds.num_states,
            height=train_ds.height,
            width=train_ds.width,
            hidden_dim=256,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    cycle_weights = _compute_class_weights(train_ds.has_cycle).to(device)
    stable_weights = _compute_class_weights(train_ds.is_stable).to(device)
    cycle_crit = nn.CrossEntropyLoss(weight=cycle_weights)
    stable_crit = nn.CrossEntropyLoss(weight=stable_weights)
    count_crit = nn.L1Loss()

    n_params = count_parameters(model)
    pos_cyc = int(train_ds.has_cycle.sum())
    pos_stb = int(train_ds.is_stable.sum())
    print(
        f"\n[Fate-{model_type.upper()}] Automaton={train_ds.meta['automaton']} | "
        f"Params={n_params:,} | Device={device} | "
        f"Train episodes={len(train_ds)} (cycles={pos_cyc}, stable={pos_stb})"
    )

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, targets in train_loader:
            x = x.to(device)
            y_cyc = targets["has_cycle"].to(device)
            y_stb = targets["is_stable"].to(device)
            y_cnt = targets["final_frac"].to(device)

            optimizer.zero_grad()
            out = model(x)
            count_loss = -(y_cnt * F.log_softmax(out["count_logits"], dim=-1)).sum(dim=-1).mean()
            loss = (
                cycle_crit(out["has_cycle"], y_cyc)
                + stable_crit(out["is_stable"], y_stb)
                + 5.0 * count_loss
            )
            loss.backward()
            optimizer.step()

        val_m = evaluate_fate(model, val_loader, cycle_crit, stable_crit, count_crit, num_cells, device)
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | val_loss={val_m['loss']:.3f} | "
                f"Q5_cycle={val_m['cycle_acc']:.1f}% (F1={val_m['cycle_f1']:.1f}%) | "
                f"Q2_stable={val_m['stable_acc']:.1f}% (F1={val_m['stable_f1']:.1f}%) | "
                f"Q4_MAE=±{val_m['count_mae_cells']:.1f} cells"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_m = evaluate_fate(model, test_loader, cycle_crit, stable_crit, count_crit, num_cells, device)

    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{train_ds.meta['automaton']}_fate_{model_type}.pt"
    torch.save(
        {
            "model_type": f"fate_{model_type}",
            "state_dict": model.state_dict(),
            "meta": train_ds.meta,
            "test_metrics": test_m,
        },
        ckpt_path,
    )

    print(
        f"  --> TEST [Fate-{model_type.upper()}]: "
        f"Q5_cycle={test_m['cycle_acc']:.1f}% (F1={test_m['cycle_f1']:.1f}%) | "
        f"Q2_stable={test_m['stable_acc']:.1f}% (F1={test_m['stable_f1']:.1f}%) | "
        f"Q4_MAE=±{test_m['count_mae_cells']:.1f}/{num_cells} cells | "
        f"saved={ckpt_path}"
    )
    return model, test_m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FateCNN and/or FateMLP for Q2, Q4, Q5.")
    parser.add_argument("--data", type=Path, default=Path("data/game_of_life"))
    parser.add_argument("--model", choices=["cnn", "mlp", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()

    models_to_run = ["cnn", "mlp"] if args.model == "both" else [args.model]
    for m in models_to_run:
        train_fate_model(
            model_type=m,
            data_dir=args.data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
