# CelLab — Deliverable 3 Dataset & Neural Network Contract

This document is the shared interface between:
- **Dataset Track**: Generating cellular automata trajectories and analysis labels from `cellab.core`.
- **Neural Network Track**: Training and evaluating PyTorch models (CNN / MLP) directly on the generated files.

As long as the generated files pass the **Validation Checklist** at the bottom, both tracks can work completely in parallel with zero merge conflicts.

---

## 1. Output File Layout

Generate one folder per automaton under `data/` (e.g., `game_of_life`, `brians_brain`, `seeds`):

```text
data/
├── game_of_life/
│   ├── dataset.npz        # Compressed NumPy arrays (main data)
│   └── metadata.json      # Human-readable generation config
├── brians_brain/
│   ├── dataset.npz
│   └── metadata.json
└── seeds/
    ├── dataset.npz
    └── metadata.json
```

> **Note:** Do **not** save PNG images or dump raw grids into JSON. Compressed `.npz` (`uint8`) is 20–50× smaller, loads in milliseconds, and feeds directly into both CNNs `(C, H, W)` and MLPs.

---

## 2. Exact `dataset.npz` Schema

Let:
- `E` = number of episodes (independent initial worlds)
- `T` = number of simulated steps per episode (so each episode stores `T + 1` frames: `G_0, G_1, ..., G_T`)
- `H`, `W` = grid height and width
- `S` = `num_states` (`2` for Game of Life / Seeds, `3` for Brian's Brain)

Every `dataset.npz` **must** contain these exact keys, shapes, and dtypes:

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `grids` | `(E, T + 1, H, W)` | `uint8` | Full generation trajectories. `grids[e, 0]` is $G_0$; `grids[e, t]` is $G_t$. Values must be in `0 .. S - 1`. |
| `state_counts` | `(E, T + 1, S)` | `int32` | Number of cells in each state `s` at generation `t` for episode `e`. (Supports Q4 for any `num_states`). |
| `stable_step` | `(E,)` | `int32` | First generation `t` where `G_t == G_{t+1}` within `0..T`, or `-1` if never reached. (Supports Q2). |
| `has_cycle` | `(E,)` | `uint8` | `1` if a repeating state (`G_{t1} == G_{t2}`, `t1 < t2`) occurs within `0..T`, else `0`. (Supports Q5). |
| `cycle_start` | `(E,)` | `int32` | Generation index `t1` where the cycle starts, or `-1` if `has_cycle == 0`. |
| `cycle_length` | `(E,)` | `int32` | Period `t2 - t1` of the cycle (`1` for still life, `>= 2` for oscillator), or `-1` if `has_cycle == 0`. |
| `split` | `(E,)` | `uint8` | Episode-level split assignment: `0 = train`, `1 = val`, `2 = test`. |

### Important: Episode-Level Splitting
`split` **must** be assigned per episode (not per frame). If frames from the same episode appear in both `train` and `test`, the model leaks temporal correlations and inflates test accuracy.
Recommended ratio: **70% train (`0`), 15% val (`1`), 15% test (`2`)**.

---

## 3. Exact `metadata.json` Schema

Place alongside `dataset.npz`:

```json
{
  "schema_version": "1.0",
  "automaton": "game_of_life",
  "preset_name": "Conway's Game of Life",
  "num_states": 2,
  "state_names": ["Dead", "Alive"],
  "height": 16,
  "width": 16,
  "boundary_mode": "toroidal",
  "neighborhood": "moore",
  "num_episodes": 1000,
  "num_steps": 25,
  "seed": 42,
  "init_densities": [0.1, 0.2, 0.3, 0.4, 0.5],
  "split_counts": {
    "train": 700,
    "val": 150,
    "test": 150
  }
}
```

> **Crucial for CNN padding:** `boundary_mode` in `metadata.json` (`"toroidal"` or `"fixed"`) tells the NN whether to use `padding_mode="circular"` or `padding_mode="zeros"` in `Conv2d` layers.

---

## 4. Generation Guidelines (For Good ML Signal)

1. **Recommended Sizes**:
   - Grid size: `16x16` (or `20x20`) — fast to generate and train, large enough for rich patterns.
   - Episodes: `E = 500` to `1000` per automaton.
   - Steps: `T = 20` to `30` per episode.
   - *(Example: `1000 × 21 × 16 × 16` `uint8` is only ~5.3 MB uncompressed, ~1 MB compressed, and yields **20,000** `(G_t, G_{t+1})` pairs!)*
2. **Diverse Initial Densities**:
   - Do **not** generate every episode with the same density (e.g. always 0.3).
   - Sample initial densities across a range (e.g. `[0.05, 0.1, 0.2, 0.3, 0.5, 0.7]`) so the NN sees sparse worlds, dense worlds, extinctions, still lifes, oscillators, and chaotic regimes.
   - For **Brian's Brain** (3 states), include some episodes with initial `DYING` (`2`) cells as well as `FIRING` (`1`) cells so the NN sees all transitions (`0->1`, `1->2`, `2->0`).
3. **Deterministic Seed**:
   - Fix `random.seed(seed)` / `np.random.seed(seed)` and record it in `metadata.json` for reproducibility.
4. **Bonus Small OOD Test File (Optional)**:
   - Generating a tiny `40x40` test set (`E = 50, T = 10`) lets the CNN prove **size generalization** (trained on `16x16`, tested on `40x40`).

---

## 5. How the Neural Network Will Consume This Dataset

The NN track will read `dataset.npz` and support multiple experiments without changing the dataset:

1. **Task A — Next-Step Prediction ($G_t \to G_{t+1}$, Neural CA)**:
   - Input `X`: `grids[e, t]` converted to one-hot `(B, S, H, W)` (`float32`).
   - Target `Y`: `grids[e, t + 1]` as class indices `(B, H, W)` (`int64`).
   - Models: **2D CNN** (`Conv2d(3×3)` + `Conv2d(1×1)`) vs. **MLP** baseline, trained with `nn.CrossEntropyLoss()`.
2. **Task B — Multi-Step Jump ($G_t \to G_{t+k}$, Q1)**:
   - Same input/target format, stepping by `k` (e.g., `k = 5`).
3. **Task C — Global Fate & Population Prediction (Q2, Q4, Q5)**:
   - Input `X`: `grids[e, 0]` (or first 3 frames stacked).
   - Targets: `has_cycle[e]` (binary classification), `stable_step[e] != -1` (stability classification), or `state_counts[e, -1]` (cell count regression).

---

## 6. Validation Checklist (Run Before Handing Off)

Run this snippet after generating any `dataset.npz` to verify 100% contract compliance:

```python
import json
from pathlib import Path
import numpy as np

def validate_dataset(folder: str | Path) -> None:
    folder = Path(folder)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    data = np.load(folder / "dataset.npz")

    required = ["grids", "state_counts", "stable_step", "has_cycle", "cycle_start", "cycle_length", "split"]
    for key in required:
        assert key in data, f"Missing key: {key}"

    E = meta["num_episodes"]
    T = meta["num_steps"]
    H, W = meta["height"], meta["width"]
    S = meta["num_states"]

    grids = data["grids"]
    assert grids.shape == (E, T + 1, H, W), f"Bad grids shape: {grids.shape}"
    assert grids.dtype == np.uint8, f"Expected uint8, got {grids.dtype}"
    assert grids.min() >= 0 and grids.max() < S, f"State out of range [0, {S-1}]"

    assert data["state_counts"].shape == (E, T + 1, S)
    assert data["stable_step"].shape == (E,)
    assert data["has_cycle"].shape == (E,)
    assert data["cycle_start"].shape == (E,)
    assert data["cycle_length"].shape == (E,)
    assert data["split"].shape == (E,)
    assert set(np.unique(data["split"])).issubset({0, 1, 2})

    print(f"OK: {folder.name} ({E} episodes x {T+1} frames of {H}x{W}, {S} states)")
```
