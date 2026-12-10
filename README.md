# CelLab - Cellular Automata Simulation & Analysis System

An extensible cellular automata simulation framework built for the Artificial Intelligence laboratory project (**Project CelLab**).

Based on the architectural sketch from **L3 Deliverable 1**, this repository implements **L6 Deliverable 2** (automata modeling, state transitions, experiment parameters, state storage & recovery, and simulation analytics) while preparing the foundation for future deliverables (L11 ML experiment and L13 NLP parser).

---

## Key Features (Deliverable 2)

- **Rule Model**: Flexible transition rules with support for neighbor count ranges (`min_count <= count <= max_count`), specific neighbor states, and unconditional state decays (e.g. Brian's Brain `FIRING -> DYING`).
- **2D World (Grid)**: Matrix state supporting configurable boundary conditions (**Toroidal** wrap-around and **Fixed** boundary) and neighborhoods (**Moore** 8-neighbor and **Von Neumann** 4-neighbor).
- **State Storage & Recovery**: Complete serialization and deserialization of world configurations, transition rules, experiment parameters, and full generation histories to and from JSON.
- **Preconfigured Automata**:
  1. **Conway's Game of Life** ($B3/S23$ - classic 2-state oscillator & still-life benchmark).
  2. **Brian's Brain** (3-state: OFF, FIRING, DYING - decay & birth).
  3. **Seeds** ($B2/S$ - pure birth chaos model).
- **Analysis Engine**: Built-in support to answer the 5 core project questions:
  1. *What is the state after $N$ iterations?*
  2. *When does the system reach a stable state?*
  3. *Does a particular configuration ever occur?*
  4. *How many cells of type $X$ exist after $N$ iterations?*
  5. *Does the simulation enter a cycle (periodic orbit)?*

---



## Repository Structure

```
cellab/
├── cellab/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── rule.py         # Rule dataclass and matching logic
│   │   ├── grid.py         # 2D Grid, boundary modes, neighbor counting
│   │   ├── automaton.py    # Main CellularAutomaton class & step engine
│   │   ├── storage.py      # JSON State storage and recovery (Deliverable 2)
│   │   ├── presets.py      # Loads the games from the JSON rule files
│   │   └── analysis.py     # Solvers for the 5 project questions
│   ├── rules/              # One JSON file per game (the rules live here, not in code)
│   │   ├── game_of_life.json
│   │   ├── brians_brain.json
│   │   └── seeds.json
│   ├── gui/                # PySide6 desktop interface (front end only)
│   │   ├── __init__.py     # main() starts the app
│   │   ├── main_window.py  # Window layout and controls
│   │   ├── grid_view.py    # Widget that draws the grid
│   │   └── style.py        # Dark theme
│   ├── ml/                 # Deliverable 3: PyTorch dataset, FateCNN/FateMLP, trainer
│   │   ├── __init__.py
│   │   ├── contract.py     # Dataset contract validator & dev helper
│   │   ├── dataset.py      # PyTorch EpisodeFateDataset
│   │   ├── models.py       # FateCNN vs. FateMLP architectures
│   │   ├── predictor.py    # Inference wrapper used by the GUI
│   │   └── train_fate.py   # Training & evaluation script (Q2, Q4, Q5)
│   ├── dataset.py          # Deliverable 3: dataset generator (NumPy)
│   └── nlp.py              # Natural language -> rules (placeholder for L13)
├── checkpoints/            # Pretrained FateCNN weights (*_fate_cnn.pt) for the GUI
├── data/                   # Official generated datasets (1,000 episodes + *_ood)
├── tests/
│   ├── __init__.py
│   ├── test_automata.py    # Comprehensive unit tests for Deliverable 2
│   └── test_dataset.py     # Tests for the Deliverable 3 dataset generator
├── demo_deliverable2.py    # Live terminal demonstration script
├── generate_dataset.py     # Builds data/ for Deliverable 3 (see DATASET_CONTRACT.md)
├── run_gui.py              # Starts the desktop interface
├── requirements.txt        # PySide6 (only needed for the interface)
├── requirements-ml.txt     # NumPy, PyTorch, scikit-learn (Deliverable 3)
├── DATASET_CONTRACT.md     # Dataset format shared by the dataset and NN tracks
├── EXPERIMENTS.md          # Deliverable 3 neural network experiments & results
├── README.md               # Project documentation & team guide
└── .gitignore
```

---

## Rule Files

Each game's rules are stored in a JSON file in `cellab/rules/`. Example (`seeds.json`):

```json
{
  "name": "Seeds",
  "num_states": 2,
  "state_names": ["Dead", "Alive"],
  "neighborhood": "moore",
  "rule_notation": "B2/S",
  "rules": [
    {"current_state": 0, "next_state": 1, "target_neighbor_state": 1, "min_count": 2, "max_count": 2,
     "description": "Birth: exactly 2 live neighbors"},
    {"current_state": 1, "next_state": 0, "target_neighbor_state": null,
     "description": "Death: all alive cells die"}
  ]
}
```

- `name`, `num_states` and `rules` are required; `state_names`, `neighborhood` (`moore` / `von_neumann`) and `rule_notation` are optional.
- Rules are checked in order; the first matching rule decides the next state. `target_neighbor_state: null` means the rule always applies.
- **To add a new game**, drop a new `.json` file in `cellab/rules/`. It appears in the window's Game list automatically.
- In code: `create_automaton("seeds", width=40, height=40)` or `create_automaton("path/to/file.json")`.

---

## Desktop Interface

Install PySide6 once, then start the window:

```bash
pip install -r requirements.txt
python run_gui.py
```

- **Left:** the grid. Click a cell to change its state, or drag to paint. The **Grid size** box above it switches between 16×16 (the size FateCNN was trained on), 24, 32, 40 (default), 64 and 100; a new size starts from a random grid of the current game, and every button (Step, Questions, Predict Q2/Q4/Q5, Verify Exact) then works on that grid. Opening a dataset or loading a file sets the box to that grid's size.
- **Right:** pick the game, then Play / Step / Random / Clear and adjust the speed. **Run tests** runs the test suite and shows the results.
- **Save / Load:** stores the current grid, rules and generation number in a JSON file (via `StorageManager`) and loads it back. Files made by `demo_deliverable2.py` can be loaded too.
- **Dataset:** *Open dataset…* opens a `dataset.npz` made by `generate_dataset.py` (e.g. `data/game_of_life/dataset.npz`). The episode's first generation goes on the grid; ◀ / ▶ / *Random* (or typing a number) change the episode. Play / Step then run it with the engine, and below the buttons you see the episode's split and labels and whether each generation is the same as the one stored in the dataset. Needs NumPy (`requirements-ml.txt`).
- **Questions (Exact, any N):** select any of the 5 project questions (`Q1`–`Q5`), set `N` (`1..500`, default `100`), and click **Ask**. `Q1` advances the canvas by `N` steps; `Q2`–`Q5` run `SimulationAnalyzer` without mutating the current grid (`Q3` accepts a small sub-matrix pattern with `.` wildcards).
- **Neural Predictor (FateCNN):** click **Predict Q2/Q4/Q5** to predict cycle, stability, and step-25 cell counts directly from the current grid in **0 simulation steps** using the pretrained `FateCNN` checkpoint, and **Verify Exact (25)** to compare against exact ground truth.
- **Rules in natural language:** a text box for the L13 NLP update. It calls `parse_rules` in `cellab/nlp.py`, which is a placeholder for now.

---

## Testing & Verification

Run the full test suite with Python's built-in `unittest` (no external dependencies required):

```bash
python3 -m unittest discover tests
```

Run the live Deliverable 2 demonstration:

```bash
python3 demo_deliverable2.py
```

---

## Dataset (Deliverable 3)

The dataset for the NN experiment follows [`DATASET_CONTRACT.md`](DATASET_CONTRACT.md). Generate it with:

```bash
pip install -r requirements-ml.txt
python generate_dataset.py --ood
```

This writes, for Game of Life, Brian's Brain and Seeds (about 30 seconds in total):

- `data/<automaton>/`: 1000 episodes of 16x16 grids, 25 steps each (26 frames), split 70/15/15 by episode.
- `data/<automaton>_ood/`: 50 episodes of 40x40, 10 steps, all in the test split, to check that a CNN trained on 16x16 works on larger grids.

Each folder has `dataset.npz` (`grids`, `state_counts`, `stable_step`, `has_cycle`, `cycle_start`, `cycle_length`, `split`, plus the extra `init_density`) and `metadata.json`. Every folder is checked against the contract before the script ends. Initial densities are spread over `0.05, 0.1, 0.2, 0.3, 0.5, 0.7`; for Brian's Brain the starting cells are both FIRING and DYING. The seed is fixed (`--seed 42`), so the same command gives the same data. The generated `data/` folder is kept in git, so everyone trains on exactly the same files. Run `python generate_dataset.py --help` for the other options (`--episodes`, `--steps`, `--size`, `--automata`, `--boundary`).

Labels only look at generations `0..T`: `-1` means "not within T steps", not "never". A stable episode (`stable_step != -1`) is also a cycle of length 1.

Loading it for training:

```python
from cellab.dataset import load_dataset

d = load_dataset("data/game_of_life")
grids, split = d["arrays"]["grids"], d["arrays"]["split"]   # (E, T+1, H, W) uint8, (E,)
train = grids[split == 0]
X, Y = train[:, :-1], train[:, 1:]                           # pairs G_t -> G_{t+1}
```

---

## Neural Network Experiment (Deliverable 3)

Instead of running step-by-step iterations, **`FateCNN`** (`cellab/ml/models.py`) predicts global answers (**Q2** stability, **Q4** cell population, **Q5** cycle detection over 25 steps) directly from $G_0$ in a single forward pass, and is benchmarked against a flattened **`FateMLP`** baseline.

Train and evaluate on any dataset in `data/`:

```bash
pip install -r requirements-ml.txt
python -m cellab.ml.train_fate --data data/game_of_life --model both --epochs 50
python -m cellab.ml.train_fate --data data/brians_brain --model both --epochs 50
python -m cellab.ml.train_fate --data data/seeds --model both --epochs 50
```

| Automaton | Model | Q5 Cycle (Acc / F1) | Q2 Stable (Acc / F1) | Q4 Count MAE | Works on `40×40` GUI |
| :--- | :--- | :---: | :---: | ---: | :---: |
| **Game of Life** | `FateCNN` | **90.7% / 88.9%** | **89.3% / 85.7%** | **±12.0 / 256** | **Yes** |
| **Brian's Brain** | `FateCNN` | **79.3% / 67.4%** | **80.0% / 65.1%** | **±8.6 / 256** | **Yes** |
| **Seeds** | `FateCNN` | **94.0% / 84.2%** | **94.7% / 85.7%** | **±11.0 / 256** | **Yes** |

Full experimental details and `FateCNN` vs. `FateMLP` comparisons are documented in [`EXPERIMENTS.md`](EXPERIMENTS.md). Pretrained `FateCNN` weights (`checkpoints/*_fate_cnn.pt`) are included so the GUI works out of the box.

---

## State Storage Example

```python
from cellab.core.presets import create_game_of_life
from cellab.core.storage import StorageManager

# 1. Initialize and run
ca = create_game_of_life(width=10, height=10)
ca.run(10)

# 2. Save full state and history
StorageManager.save(ca, "simulation_checkpoint.json")

# 3. Recover state anytime
recovered_ca = StorageManager.load("simulation_checkpoint.json")
recovered_ca.step()  # continues seamlessly from generation 10
```
