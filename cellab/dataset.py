"""
Deliverable 3 - dataset generator.

Builds the training data for the NN track exactly as described in
DATASET_CONTRACT.md: one folder per automaton under `data/`, each holding
`dataset.npz` (trajectories + labels for the 5 questions) and `metadata.json`.

The simulation itself is done by `cellab.core` (the same engine the GUI uses),
so the dataset always follows the rules in `cellab/rules/*.json`. This module
only adds NumPy on top; the core library stays standard-library only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from .core.grid import BoundaryMode
from .core.presets import Preset, create_automaton, load_preset

SCHEMA_VERSION = "1.0"

# Recommended values from DATASET_CONTRACT.md, section 4
DEFAULT_AUTOMATA = ("game_of_life", "brians_brain", "seeds")
DEFAULT_DENSITIES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
DEFAULT_EPISODES = 1000
DEFAULT_STEPS = 25
DEFAULT_SIZE = 16
DEFAULT_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test
SPLIT_NAMES = ("train", "val", "test")

# Optional out-of-distribution test set (size generalization, contract 4.4)
OOD_SIZE = 40
OOD_EPISODES = 50
OOD_STEPS = 10
OOD_SUFFIX = "_ood"
OOD_SPLIT_RATIOS = (0.0, 0.0, 1.0)  # the OOD set is only for testing

REQUIRED_KEYS = (
    "grids", "state_counts", "stable_step", "has_cycle",
    "cycle_start", "cycle_length", "split",
)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def random_initial_grid(
    rng: np.random.Generator,
    height: int,
    width: int,
    num_states: int,
    density: float,
) -> np.ndarray:
    """
    Random starting world: each cell is non-zero with probability `density`.
    A non-zero cell gets one of the states 1 .. num_states - 1 uniformly, so for
    Brian's Brain the start has both FIRING (1) and DYING (2) cells and the NN
    sees every transition (0->1, 1->2, 2->0).
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"Density must be between 0 and 1, got {density}")
    occupied = rng.random((height, width)) < density
    states = rng.integers(1, num_states, size=(height, width))
    return np.where(occupied, states, 0).astype(np.uint8)


def simulate_episode(
    preset: Preset,
    initial: np.ndarray,
    num_steps: int,
    boundary_mode: BoundaryMode = BoundaryMode.TOROIDAL,
) -> np.ndarray:
    """Runs the core engine for `num_steps` and returns frames G_0 .. G_T as (T + 1, H, W) uint8."""
    height, width = initial.shape
    ca = create_automaton(
        preset, width=width, height=height,
        initial_matrix=initial.tolist(), boundary_mode=boundary_mode,
    )
    ca.run(num_steps)
    frames = [g.cells for g in ca.history] + [ca.grid.cells]
    return np.asarray(frames, dtype=np.uint8)


def compute_labels(frames: np.ndarray, num_states: int) -> Dict[str, np.ndarray]:
    """
    Labels for one episode (frames has shape (T + 1, H, W)), as defined in the contract:
      state_counts  (T + 1, S)  cells in each state at each generation        (Q4)
      stable_step   first t with G_t == G_{t+1}, or -1                       (Q2)
      has_cycle     1 if some G_t1 == G_t2 with t1 < t2 <= T, else 0          (Q5)
      cycle_start   t1 of the first repetition, or -1
      cycle_length  t2 - t1 (1 = still life, >= 2 = oscillator), or -1
    Labels only look at generations 0 .. T: -1 means "not within T steps".
    """
    n_frames = frames.shape[0]
    flat = frames.reshape(n_frames, -1)

    state_counts = np.stack(
        [(flat == s).sum(axis=1) for s in range(num_states)], axis=1
    ).astype(np.int32)

    stable_step = -1
    for t in range(n_frames - 1):
        if np.array_equal(frames[t], frames[t + 1]):
            stable_step = t
            break

    # First generation that repeats an earlier one (same logic as SimulationAnalyzer.detect_cycle)
    cycle_start, cycle_length = -1, -1
    first_seen: Dict[bytes, int] = {}
    for t in range(n_frames):
        key = flat[t].tobytes()
        if key in first_seen:
            cycle_start = first_seen[key]
            cycle_length = t - cycle_start
            break
        first_seen[key] = t

    return {
        "state_counts": state_counts,
        "stable_step": np.int32(stable_step),
        "has_cycle": np.uint8(cycle_start != -1),
        "cycle_start": np.int32(cycle_start),
        "cycle_length": np.int32(cycle_length),
    }


def assign_splits(
    num_episodes: int,
    rng: np.random.Generator,
    ratios: Sequence[float] = SPLIT_RATIOS,
) -> np.ndarray:
    """
    Episode-level split (0 = train, 1 = val, 2 = test). Whole episodes go to one
    split, so frames of the same trajectory never end up in both train and test.
    """
    n_train = int(round(num_episodes * ratios[0]))
    n_val = int(round(num_episodes * ratios[1]))
    n_val = min(n_val, num_episodes - n_train)
    n_test = num_episodes - n_train - n_val
    split = np.array([0] * n_train + [1] * n_val + [2] * n_test, dtype=np.uint8)
    rng.shuffle(split)
    return split


# ---------------------------------------------------------------------------
# Whole dataset
# ---------------------------------------------------------------------------

def build_dataset(
    automaton: Union[str, Path, Preset],
    num_episodes: int = DEFAULT_EPISODES,
    num_steps: int = DEFAULT_STEPS,
    height: int = DEFAULT_SIZE,
    width: int = DEFAULT_SIZE,
    seed: int = DEFAULT_SEED,
    densities: Iterable[float] = DEFAULT_DENSITIES,
    boundary_mode: BoundaryMode = BoundaryMode.TOROIDAL,
    split_ratios: Sequence[float] = SPLIT_RATIOS,
) -> Dict[str, object]:
    """
    Simulates `num_episodes` random worlds and returns (arrays, metadata) in memory.
    Densities are spread evenly over the episodes (episode e uses densities[e % k]);
    the split is drawn at random, so every split sees every density.
    """
    preset = automaton if isinstance(automaton, Preset) else load_preset(automaton)
    densities = [float(d) for d in densities]
    if num_episodes < 1 or num_steps < 1:
        raise ValueError("num_episodes and num_steps must be at least 1")
    if not densities:
        raise ValueError("At least one initial density is required")
    boundary_mode = BoundaryMode(boundary_mode)
    S = preset.num_states

    rng = np.random.default_rng(seed)
    grids = np.empty((num_episodes, num_steps + 1, height, width), dtype=np.uint8)
    state_counts = np.empty((num_episodes, num_steps + 1, S), dtype=np.int32)
    stable_step = np.empty(num_episodes, dtype=np.int32)
    has_cycle = np.empty(num_episodes, dtype=np.uint8)
    cycle_start = np.empty(num_episodes, dtype=np.int32)
    cycle_length = np.empty(num_episodes, dtype=np.int32)
    init_density = np.empty(num_episodes, dtype=np.float32)

    for e in range(num_episodes):
        density = densities[e % len(densities)]
        initial = random_initial_grid(rng, height, width, S, density)
        frames = simulate_episode(preset, initial, num_steps, boundary_mode)
        labels = compute_labels(frames, S)

        grids[e] = frames
        state_counts[e] = labels["state_counts"]
        stable_step[e] = labels["stable_step"]
        has_cycle[e] = labels["has_cycle"]
        cycle_start[e] = labels["cycle_start"]
        cycle_length[e] = labels["cycle_length"]
        init_density[e] = density

    split = assign_splits(num_episodes, rng, split_ratios)

    arrays = {
        "grids": grids,
        "state_counts": state_counts,
        "stable_step": stable_step,
        "has_cycle": has_cycle,
        "cycle_start": cycle_start,
        "cycle_length": cycle_length,
        "split": split,
        # Extra (not required by the contract): density used for each episode's G_0
        "init_density": init_density,
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "automaton": preset.key,
        "preset_name": preset.name,
        "num_states": S,
        "state_names": list(preset.state_names),
        "height": height,
        "width": width,
        "boundary_mode": boundary_mode.value,
        "neighborhood": preset.neighborhood.value,
        "num_episodes": num_episodes,
        "num_steps": num_steps,
        "seed": seed,
        "init_densities": densities,
        "split_counts": {
            name: int((split == i).sum()) for i, name in enumerate(SPLIT_NAMES)
        },
    }
    return {"arrays": arrays, "metadata": metadata}


def save_dataset(dataset: Dict[str, object], folder: Union[str, Path]) -> Path:
    """Writes dataset.npz (compressed) and metadata.json into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "dataset.npz", **dataset["arrays"])
    (folder / "metadata.json").write_text(
        json.dumps(dataset["metadata"], indent=2), encoding="utf-8"
    )
    return folder


def generate_dataset(
    automaton: Union[str, Path, Preset],
    out_dir: Union[str, Path] = "data",
    folder_name: Optional[str] = None,
    **kwargs,
) -> Path:
    """Builds and saves one automaton's dataset to out_dir/<automaton> (or out_dir/<folder_name>)."""
    dataset = build_dataset(automaton, **kwargs)
    name = folder_name or dataset["metadata"]["automaton"]
    return save_dataset(dataset, Path(out_dir) / name)


def load_dataset(folder: Union[str, Path]) -> Dict[str, object]:
    """Reads a generated dataset back: {"arrays": {key: ndarray}, "metadata": dict}."""
    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    with np.load(folder / "dataset.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return {"arrays": arrays, "metadata": metadata}


# ---------------------------------------------------------------------------
# Validation (contract section 6, plus consistency checks on the labels)
# ---------------------------------------------------------------------------

def validate_dataset(folder: Union[str, Path], verbose: bool = True) -> None:
    """Raises AssertionError if the dataset in `folder` breaks DATASET_CONTRACT.md."""
    folder = Path(folder)
    loaded = load_dataset(folder)
    meta, data = loaded["metadata"], loaded["arrays"]

    for key in REQUIRED_KEYS:
        assert key in data, f"Missing key: {key}"

    E, T = meta["num_episodes"], meta["num_steps"]
    H, W = meta["height"], meta["width"]
    S = meta["num_states"]

    grids = data["grids"]
    assert grids.shape == (E, T + 1, H, W), f"Bad grids shape: {grids.shape}"
    assert grids.dtype == np.uint8, f"Expected uint8, got {grids.dtype}"
    assert grids.min() >= 0 and grids.max() < S, f"State out of range [0, {S - 1}]"

    expected = {
        "state_counts": ((E, T + 1, S), np.int32),
        "stable_step": ((E,), np.int32),
        "has_cycle": ((E,), np.uint8),
        "cycle_start": ((E,), np.int32),
        "cycle_length": ((E,), np.int32),
        "split": ((E,), np.uint8),
    }
    for key, (shape, dtype) in expected.items():
        assert data[key].shape == shape, f"Bad {key} shape: {data[key].shape}, expected {shape}"
        assert data[key].dtype == dtype, f"Bad {key} dtype: {data[key].dtype}, expected {np.dtype(dtype)}"

    split = data["split"]
    assert set(np.unique(split).tolist()).issubset({0, 1, 2}), "split must only contain 0, 1, 2"
    for i, name in enumerate(SPLIT_NAMES):
        assert int((split == i).sum()) == meta["split_counts"][name], f"split_counts[{name}] mismatch"

    # Label consistency
    assert (data["state_counts"].sum(axis=2) == H * W).all(), "state_counts must sum to H * W"
    has_cycle = data["has_cycle"].astype(bool)
    assert set(np.unique(data["has_cycle"]).tolist()).issubset({0, 1}), "has_cycle must be 0 or 1"
    assert (data["cycle_start"][~has_cycle] == -1).all() and (data["cycle_length"][~has_cycle] == -1).all(), \
        "cycle_start / cycle_length must be -1 when has_cycle == 0"
    assert (data["cycle_start"][has_cycle] >= 0).all() and (data["cycle_length"][has_cycle] >= 1).all(), \
        "cycle_start >= 0 and cycle_length >= 1 when has_cycle == 1"
    assert (data["cycle_start"] + data["cycle_length"] <= T).all(), "cycle must end within 0..T"
    stable = data["stable_step"]
    assert ((stable == -1) | ((stable >= 0) & (stable < T))).all(), "stable_step must be -1 or in 0..T-1"
    assert has_cycle[stable != -1].all(), "a stable episode is a cycle of length 1"

    if verbose:
        counts = meta["split_counts"]
        print(
            f"OK: {folder.name} ({E} episodes x {T + 1} frames of {H}x{W}, {S} states) | "
            f"train/val/test = {counts['train']}/{counts['val']}/{counts['test']} | "
            f"stable {int((stable != -1).sum())}, cycle {int(has_cycle.sum())}"
        )


def summarize(folder: Union[str, Path]) -> List[str]:
    """Short human-readable statistics, handy for the report."""
    loaded = load_dataset(folder)
    meta, data = loaded["metadata"], loaded["arrays"]
    E = meta["num_episodes"]
    stable = data["stable_step"]
    cyc = data["has_cycle"].astype(bool)
    oscill = cyc & (data["cycle_length"] >= 2)
    alive_final = data["state_counts"][:, -1, 1:].sum(axis=1)
    lines = [
        f"{meta['preset_name']} ({meta['automaton']}): {E} episodes, "
        f"{meta['height']}x{meta['width']}, T = {meta['num_steps']}",
        f"  stable within T:   {int((stable != -1).sum()):5d} ({(stable != -1).mean():.0%})",
        f"  oscillator (p>=2): {int(oscill.sum()):5d} ({oscill.mean():.0%})",
        f"  no repeat in T:    {int((~cyc).sum()):5d} ({(~cyc).mean():.0%})",
        f"  extinct at T:      {int((alive_final == 0).sum()):5d} ({(alive_final == 0).mean():.0%})",
    ]
    return lines
