# CelLab — Deliverable 3 Neural Network Experiments Log

This document records all neural network experiments conducted for **Deliverable 3 (L11)**, comparing architectures on the CelLab dataset contract (`DATASET_CONTRACT.md`) to select the best model for integration into the desktop GUI (`cellab/gui/`).

---

## Experimental Setup

- **Framework / Device**: PyTorch (`2.15.0`) on Apple Silicon GPU (`mps`)
- **Optimizer & Loss**: `Adam(lr=3e-3)`, `CrossEntropyLoss` (per-cell classification over `num_states`)
- **Data Splitting**: Strict **episode-level split** (`70% train / 15% val / 15% test`) so frames from the same trajectory never leak across splits.
- **Input Encoding**: One-hot tensor `(B, num_states, H, W)` (`float32`).
- **Models Compared**:
  - **`CellularCNN`** (`cellab/ml/models.py`): `Conv2d(3×3, padding_mode="circular")` + `Conv2d(1×1)` + `Conv2d(1×1)`. Matches the local Moore neighborhood inductive bias and is **size-invariant**.
  - **`CellularMLP`** (`cellab/ml/models.py`): Flattened `Linear(S·H·W → 256 → 256 → S·H·W)` baseline without spatial inductive bias.

---

## Experiment 1: Next-Step Prediction ($G_t \to G_{t+1}$) — CNN vs. MLP

- **Dataset**: Dev benchmark (`data_dev/<automaton>/`, `80 episodes × 16 frames` of `16×16`, `840` train pairs, `180` val pairs, `180` test pairs, `25 epochs`).
- **Metrics**:
  - **Cell Acc**: % of individual cells predicted correctly.
  - **Exact-Grid Acc**: % of entire `16×16` grids predicted with **zero errors** (all 256 cells correct).
  - **5-Step Rollout ($t+5$)**: Autoregressive cell accuracy after feeding the model's own predictions back 5 times ($G_0 \to \hat{G}_1 \to \dots \to \hat{G}_5$).

| Automaton | States | Model | Parameters | Test Cell Acc | Test Exact-Grid Acc | 5-Step Rollout ($t+5$) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| **Conway's Game of Life** | 2 | **`CellularCNN`** | **1,730** | **100.00%** | **100.00%** | **100.0%** |
| **Conway's Game of Life** | 2 | `CellularMLP` | 328,704 *(190×)* | 84.27% | 0.56% | 85.1% |
| **Brian's Brain** | 3 | **`CellularCNN`** | **2,051** | **100.00%** | **100.00%** | **100.0%** |
| **Brian's Brain** | 3 | `CellularMLP` | 460,032 *(224×)* | 81.16% | 3.33% | 80.5% |
| **Seeds** | 2 | **`CellularCNN`** | **1,730** | **100.00%** | **100.00%** | **100.0%** |
| **Seeds** | 2 | `CellularMLP` | 328,704 *(190×)* | 79.80% | 0.00% | 80.1% |

### Key Findings
1. **Inductive bias beats parameter count**: `CellularCNN` uses **~200× fewer parameters** than `CellularMLP` yet reaches **100.00% exact-grid accuracy** within 10–15 epochs across all 3 automata (including 3-state Brian's Brain).
2. **Why `CellularMLP` fails**: Because an MLP assigns independent weights to every $(r, c)$ coordinate, it cannot share the transition rule across space; it quickly overfits to the majority state (`Dead`/`Off`) and fails to predict full grids (`0%–3.3%` exact-grid accuracy).
3. **Zero drift on autoregressive rollout**: Because `CellularCNN` learns the exact local rule, chaining its own predictions for 5 consecutive steps maintains **100.0% accuracy** (answering **Q1** without error).

---

## Experiment 2: Out-of-Distribution Size Generalization (`16×16 → 40×40`)

Trained strictly on `16×16` grids, then evaluated zero-shot on unseen `40×40` grids (the exact canvas size of the CelLab desktop GUI, `GRID_SIZE = 40`):

| Automaton | Model | Train Size | Test Size (OOD) | OOD Cell Acc | OOD Exact-Grid Acc |
| :--- | :--- | :---: | :---: | ---: | ---: |
| **Conway's Game of Life** | `CellularCNN` | `16×16` | `40×40` | **100.00%** | **100.00%** |
| **Brian's Brain** | `CellularCNN` | `16×16` | `40×40` | **100.00%** | **100.00%** |
| **Seeds** | `CellularCNN` | `16×16` | `40×40` | **100.00%** | **100.00%** |
| *All automata* | `CellularMLP` | `16×16` | `40×40` | *N/A* | *Incompatible (fixed input dim)* |

---

## Experiment 3: Global Fate Prediction (Q2, Q4, Q5) from $G_0$ Without Simulation

Instead of stepping forward $T$ times, `FateCNN` (`56.8k–57.2k` params) vs. `FateMLP` (`165k–231k` params) predict global answers in **one single forward pass** from $G_0$ alone:
- **Q2**: Does the world stabilize within 25 steps? (`is_stable`)
- **Q4**: How many cells of each state exist at step 25? (`final_frac`, MAE in cells out of `256`)
- **Q5**: Does the simulation enter a cycle? (`has_cycle`)

Benchmark on the official `data/<automaton>/` datasets (`1,000 episodes × 26 frames` of `16×16`, `700` train / `150` val / `150` test, `50 epochs`, class-weighted cross-entropy + distributional cross-entropy for counts):

| Automaton | Model | Params | Q5 Cycle Acc / F1 | Q2 Stable Acc / F1 | Q4 Count MAE | Size-Invariant (`40×40` GUI) |
| :--- | :--- | ---: | :---: | :---: | ---: | :---: |
| **Game of Life** | **`FateCNN`** | **56,806** | **90.7% / 88.9%** | **89.3% / 85.7%** | **±12.0 / 256** | **Yes** |
| **Game of Life** | `FateMLP` | 164,998 | 90.0% / 88.5% | 90.0% / 87.6% | ±11.6 / 256 | No |
| **Brian's Brain** | **`FateCNN`** | **57,223** | **79.3% / 67.4%** | **80.0% / 65.1%** | **±8.6 / 256** | **Yes** |
| **Brian's Brain** | `FateMLP` | 230,663 | 75.3% / 69.4% | 70.0% / 57.9% | ±9.1 / 256 | No |
| **Seeds** | **`FateCNN`** | **56,806** | **94.0% / 84.2%** | **94.7% / 85.7%** | **±11.0 / 256** | **Yes** |
| **Seeds** | `FateMLP` | 164,998 | 94.0% / 84.7% | 94.7% / 86.2% | ±9.1 / 256 | No |

### Key Findings (Why Direct Prediction Is Harder & Valuable)
1. **Predicting without simulating works on `data/`**: On the full `1,000`-episode datasets, `FateCNN` reaches **88.9% F1** on Game of Life cycle prediction and **84.2%–85.7% F1** on Seeds, with **±8.6–12.0 cells** MAE on Q4 population counts in **0 simulation steps**.
2. **Computational Irreducibility on Brian's Brain**: Because Brian's Brain generates fast traveling gliders and long chaotic transients, exact long-term prediction from $G_0$ alone is fundamentally harder (`79.3%–80.0%` acc), while `FateCNN` generalizes far better than `FateMLP` on stability (`80.0%` vs `70.0%`).
3. **Why `FateCNN` was chosen for the GUI**: Unlike `CellularCNN` (which mirrors the symbolic simulator step-by-step), `FateCNN` answers **Q2, Q4, and Q5 directly without running iterations**, and its global pooling makes it work zero-shot on the GUI's `40×40` grid (where `FateMLP` cannot run).

---

## Model Selection & GUI Integration Decision

- **Selected Model for GUI**: **`FateCNN`** (`cellab/ml/predictor.py`, `cellab/gui/main_window.py`)
- **GUI Workflow**:
  - **`Predict Q2/Q4/Q5`**: Instant 1-pass inference from the current grid (`0` simulation steps).
  - **`Verify Exact (25)`**: Runs `SimulationAnalyzer` on a 25-step clone to compare the neural prediction side-by-side against exact ground truth.
  - Zero external/agent API calls; uses only local `.pt` checkpoints.

---

## Reproducibility & Dataset Policy

- **Why `.npz` files are `.gitignore`d**: Compressed datasets should **not** be committed to GitHub. Instead, the repository tracks the deterministic generation script + `DATASET_CONTRACT.md`, allowing anyone to regenerate identical `.npz` files locally.
- **Expected Scaling on Full Dataset**:
  - `CellularCNN` ($G_t \to G_{t+1}$) already converges to **100.00%** on 80 episodes.
  - `FateCNN` (direct Q2/Q4/Q5 prediction from $G_0$) only saw `350` training episodes (`55–81` positive cycle/stability examples) in Experiment 3. Scaling to `2,000+` episodes with longer rollouts (`T >= 30`) is expected to boost `FateCNN` F1 scores and reduce overfitting.
