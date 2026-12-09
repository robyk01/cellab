# CelLab — Deliverable 3 Neural Network Experiments Log

This document records the neural network experiments conducted for **Deliverable 3 (L11)**, evaluating **direct question prediction without simulation** (`FateCNN` vs. `FateMLP`) on the official CelLab datasets (`data/<automaton>/`, contract in [`DATASET_CONTRACT.md`](DATASET_CONTRACT.md)).

---

## Experimental Setup

- **Task**: Given **only** the initial grid $G_0$ (0 simulation steps), predict global answers over the 25-step horizon:
  - **Q2**: Does the simulation reach a stable state within 25 steps? (`is_stable`)
  - **Q4**: How many cells of each state exist at step +25? (`final_frac`, evaluated via MAE in cells out of `256`)
  - **Q5**: Does the simulation enter a cycle within 25 steps? (`has_cycle`)
- **Dataset**: Official `data/<automaton>/` (`1,000 episodes × 26 frames` of `16×16` toroidal grids, `700 train / 150 val / 150 test` split strictly per episode to prevent temporal leakage).
- **Framework / Device**: PyTorch (`2.15.0`) on Apple Silicon GPU (`mps`), `50 epochs`, `Adam(lr=2e-3, weight_decay=1e-4)`.
- **Loss Function**: Class-weighted `CrossEntropyLoss` for Q2 and Q5 + distributional cross-entropy (`-sum(y * log_softmax(logits))`) for Q4 state fractions.
- **Input Encoding**: One-hot tensor `(B, num_states, H, W)` (`float32`).
- **Models Compared (`cellab/ml/models.py`)**:
  - **`FateCNN`** (`56.8k–57.2k` params): Three `3×3` `Conv2d` layers (`padding_mode="circular"`) + global `AdaptiveAvgPool2d` & `AdaptiveMaxPool2d` + 3 prediction heads. **Size-invariant** (works zero-shot on the GUI's `40×40` grid).
  - **`FateMLP`** (`165k–231k` params): Flattened `Linear(S·16·16 → 256 → 128)` baseline + 3 prediction heads. Fixed to `16×16` inputs.

---

## Results: `FateCNN` vs. `FateMLP` (Official `data/` Datasets)

| Automaton | Model | Params | Q5 Cycle (Acc / F1) | Q2 Stable (Acc / F1) | Q4 Count MAE | Size-Invariant (`40×40` GUI) |
| :--- | :--- | ---: | :---: | :---: | ---: | :---: |
| **Conway's Game of Life** *(2 states)* | **`FateCNN`** | **56,806** | **90.7% / 88.9%** | **89.3% / 85.7%** | **±12.0 / 256** | **Yes** |
| **Conway's Game of Life** *(2 states)* | `FateMLP` | 164,998 *(2.9×)* | 90.0% / 88.5% | 90.0% / 87.6% | ±11.6 / 256 | No |
| **Brian's Brain** *(3 states)* | **`FateCNN`** | **57,223** | **79.3% / 67.4%** | **80.0% / 65.1%** | **±8.6 / 256** | **Yes** |
| **Brian's Brain** *(3 states)* | `FateMLP` | 230,663 *(4.0×)* | 75.3% / 69.4% | 70.0% / 57.9% | ±9.1 / 256 | No |
| **Seeds** *(2 states)* | **`FateCNN`** | **56,806** | **94.0% / 84.2%** | **94.7% / 85.7%** | **±11.0 / 256** | **Yes** |
| **Seeds** *(2 states)* | `FateMLP` | 164,998 *(2.9×)* | 94.0% / 84.7% | 94.7% / 86.2% | ±9.1 / 256 | No |

### Key Findings
1. **Predicting without simulating works**: `FateCNN` predicts cycle and stability fate in a single forward pass (**0 simulation steps**) with **90.7% Acc / 88.9% F1** on Game of Life and **94.0%–94.7% Acc** on Seeds, while estimating step-25 cell counts within **±8.6–12.0 cells** (out of `256`).
2. **CNN generalizes better on chaotic dynamics**: On Brian's Brain (which generates fast traveling gliders and long transients — *computational irreducibility*), `FateCNN` outperforms `FateMLP` on stability (**80.0% vs. 70.0% Acc**, **65.1% vs. 57.9% F1**) while `FateMLP` overfits (`val_loss` climbs from `2.84` to `5.38`).
3. **Why `FateCNN` was chosen for the GUI**: `FateCNN` uses **3–4× fewer parameters** than `FateMLP`, answers **Q2, Q4, and Q5 instantly without running the simulator**, and generalizes across grid sizes (`16×16` training $\to$ `40×40` desktop canvas).

---

## Reproducing the Training

```bash
python -m cellab.ml.train_fate --data data/game_of_life --model both --epochs 50
python -m cellab.ml.train_fate --data data/brians_brain --model both --epochs 50
python -m cellab.ml.train_fate --data data/seeds --model both --epochs 50
```

Trained `FateCNN` checkpoints (`checkpoints/*_fate_cnn.pt`, ~228 KB each) are loaded automatically by [`cellab/ml/predictor.py`](cellab/ml/predictor.py) inside the desktop GUI (**Neural Predictor (FateCNN)** panel, zero external/agent API calls).
