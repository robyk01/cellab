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
- **Q4**: How many active cells exist at step 25? (`final_frac`, MAE in cells out of `256`)
- **Q5**: Does the simulation enter a cycle? (`has_cycle`)

Benchmark on `data_dev/<automaton>_500` (`500 episodes × 26 frames` of `16×16`, `350` train / `75` val / `75` test, `40 epochs`, class-weighted cross-entropy + L1 count loss):

| Automaton | Model | Params | Q5 Cycle Acc / F1 | Q2 Stable Acc / F1 | Q4 Count MAE |
| :--- | :--- | ---: | :---: | :---: | ---: |
| **Game of Life** | **`FateCNN`** | **56,806** | **92.0% / 81.2%** | **90.7% / 74.1%** | **±12.1 / 256 cells** |
| **Game of Life** | `FateMLP` | 164,998 | 88.0% / 75.7% | 89.3% / 71.4% | ±16.2 / 256 cells |
| **Brian's Brain** | **`FateCNN`** | **57,223** | **73.3% / 54.5%** | **69.3% / 43.9%** | **±10.6 / 256 cells** |
| **Brian's Brain** | `FateMLP` | 230,663 | 56.0% / 44.1% | 62.7% / 39.1% | ±10.6 / 256 cells |

### Key Findings (Why Direct Prediction Is Harder & Valuable)
1. **Avoiding simulation works well on Game of Life**: `FateCNN` predicts cycle/stability fate from $G_0$ alone with **90.7%–92.0% accuracy** and estimates final live population within **±12.1 cells** (out of 256), with zero simulation steps.
2. **Computational Irreducibility on Brian's Brain**: Because Brian's Brain generates fast traveling gliders and long chaotic transients, exact global prediction from $G_0$ alone is fundamentally harder (`73.3%` Q5 acc), whereas `FateMLP` severely overfits (`val_loss` climbs from `2.40` to `8.49`).
3. **Full Dataset Rerun *(Pending `data/`*)**: Once the colleague's larger dataset (`1,000+` episodes) lands in `data/`, re-run `python -m cellab.ml.train_fate --data data/<automaton> --model both` and `python -m cellab.ml.train --data data/<automaton> --step-delta 5`.

---

## Model Selection & GUI Integration Decision

- **Selected Models**:
  1. **`CellularCNN`** (`G_t -> G_{t+1}` / multi-step rollout) — **100.00% exact-grid accuracy** on all 3 automata, zero-shot `40×40` compatible.
  2. **`FateCNN`** (`G_0 -> Q2, Q4, Q5`) — **90.7%–92.0%** direct prediction on Game of Life without running the simulator.
- **Planned GUI Integration**:
  - Load local `.pt` checkpoints (zero external/agent API calls).
  - Add a **"Neural Predictor (CNN)"** option in the GUI so users can compare **NN Prediction** (instant from `G_0`) vs. **Exact Simulator (`SimulationAnalyzer`)**, or step the world with `CellularCNN`.

---

## Reproducibility & Dataset Policy

- **Why `.npz` files are `.gitignore`d**: Compressed datasets should **not** be committed to GitHub. Instead, the repository tracks the deterministic generation script + `DATASET_CONTRACT.md`, allowing anyone to regenerate identical `.npz` files locally.
- **Expected Scaling on Full Dataset**:
  - `CellularCNN` ($G_t \to G_{t+1}$) already converges to **100.00%** on 80 episodes.
  - `FateCNN` (direct Q2/Q4/Q5 prediction from $G_0$) only saw `350` training episodes (`55–81` positive cycle/stability examples) in Experiment 3. Scaling to `2,000+` episodes with longer rollouts (`T >= 30`) is expected to boost `FateCNN` F1 scores and reduce overfitting.
