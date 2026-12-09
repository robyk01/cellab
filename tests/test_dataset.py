import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from cellab import dataset as ds
except ImportError:  # NumPy is only needed for Deliverable 3 (requirements-ml.txt)
    np = None

from cellab.core.analysis import SimulationAnalyzer
from cellab.core.presets import create_automaton, load_preset


def frames_of(preset_key, matrix, steps):
    preset = load_preset(preset_key)
    return ds.simulate_episode(preset, np.array(matrix, dtype=np.uint8), steps)


@unittest.skipIf(np is None, "NumPy not installed (pip install -r requirements-ml.txt)")
class TestDatasetDeliverable3(unittest.TestCase):
    """Dataset generator for Deliverable 3, checked against DATASET_CONTRACT.md."""

    BLINKER = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    BLOCK = [
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
    ]

    def test_simulate_episode_matches_core_engine(self):
        frames = frames_of("game_of_life", self.BLINKER, 4)
        self.assertEqual(frames.shape, (5, 5, 5))
        self.assertEqual(frames.dtype, np.uint8)

        ca = create_automaton("game_of_life", 5, 5, self.BLINKER)
        ca.run(4)
        for t in range(5):
            self.assertEqual(frames[t].tolist(), ca.get_generation(t).cells)

    def test_blinker_labels(self):
        labels = ds.compute_labels(frames_of("game_of_life", self.BLINKER, 6), 2)
        self.assertEqual(int(labels["stable_step"]), -1)
        self.assertEqual(int(labels["has_cycle"]), 1)
        self.assertEqual(int(labels["cycle_start"]), 0)
        self.assertEqual(int(labels["cycle_length"]), 2)
        self.assertEqual(labels["state_counts"].shape, (7, 2))
        self.assertTrue((labels["state_counts"][:, 1] == 3).all())

    def test_block_is_stable_and_a_cycle_of_length_1(self):
        labels = ds.compute_labels(frames_of("game_of_life", self.BLOCK, 3), 2)
        self.assertEqual(int(labels["stable_step"]), 0)
        self.assertEqual(int(labels["has_cycle"]), 1)
        self.assertEqual(int(labels["cycle_start"]), 0)
        self.assertEqual(int(labels["cycle_length"]), 1)

    def test_extinction_is_stable(self):
        single = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        labels = ds.compute_labels(frames_of("game_of_life", single, 3), 2)
        self.assertEqual(int(labels["stable_step"]), 1)  # G_1 == G_2 == empty
        self.assertEqual(labels["state_counts"][-1].tolist(), [9, 0])

    def test_no_repeat_within_T(self):
        # A glider on 8x8 needs 32 steps to come back, so nothing repeats in 5 steps
        glider = [[0] * 8 for _ in range(8)]
        for r, c in [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
            glider[r][c] = 1
        labels = ds.compute_labels(frames_of("game_of_life", glider, 5), 2)
        self.assertEqual(int(labels["stable_step"]), -1)
        self.assertEqual(int(labels["has_cycle"]), 0)
        self.assertEqual(int(labels["cycle_start"]), -1)
        self.assertEqual(int(labels["cycle_length"]), -1)

    def test_labels_agree_with_simulation_analyzer(self):
        rng = np.random.default_rng(0)
        for key in ("game_of_life", "brians_brain", "seeds"):
            preset = load_preset(key)
            for density in (0.1, 0.3, 0.6):
                initial = ds.random_initial_grid(rng, 8, 8, preset.num_states, density)
                T = 20
                labels = ds.compute_labels(ds.simulate_episode(preset, initial, T), preset.num_states)

                ca = create_automaton(key, 8, 8, initial.tolist())
                ca.run(T)
                stable = SimulationAnalyzer.reaches_stable_state(ca, max_steps=0)
                cycle = SimulationAnalyzer.detect_cycle(ca, max_steps=0)
                self.assertEqual(int(labels["stable_step"]), -1 if stable is None else stable)
                self.assertEqual(
                    (int(labels["cycle_start"]), int(labels["cycle_length"])),
                    (-1, -1) if cycle is None else cycle,
                )
                for s in range(preset.num_states):
                    self.assertEqual(
                        int(labels["state_counts"][T, s]),
                        SimulationAnalyzer.count_cells_of_type(ca, s, T),
                    )

    def test_brians_brain_start_has_firing_and_dying_cells(self):
        grid = ds.random_initial_grid(np.random.default_rng(1), 16, 16, 3, 0.5)
        self.assertEqual(set(np.unique(grid).tolist()), {0, 1, 2})

    def test_splits_are_per_episode_70_15_15(self):
        split = ds.assign_splits(1000, np.random.default_rng(0))
        self.assertEqual(split.dtype, np.uint8)
        self.assertEqual([int((split == i).sum()) for i in range(3)], [700, 150, 150])
        self.assertFalse((split[:700] == 0).all())  # shuffled, not in order

        ood = ds.assign_splits(50, np.random.default_rng(0), ds.OOD_SPLIT_RATIOS)
        self.assertTrue((ood == 2).all())

    def test_generated_dataset_passes_contract_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("game_of_life", "brians_brain", "seeds"):
                folder = ds.generate_dataset(key, out_dir=tmp, num_episodes=40, num_steps=6,
                                             height=8, width=8, seed=3)
                ds.validate_dataset(folder, verbose=False)

                meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                preset = load_preset(key)
                self.assertEqual(meta["automaton"], key)
                self.assertEqual(meta["num_states"], preset.num_states)
                self.assertEqual(meta["state_names"], preset.state_names)
                self.assertEqual(meta["boundary_mode"], "toroidal")
                self.assertEqual(sum(meta["split_counts"].values()), 40)

    def test_same_seed_gives_same_dataset(self):
        a = ds.build_dataset("seeds", num_episodes=10, num_steps=4, height=6, width=6, seed=7)
        b = ds.build_dataset("seeds", num_episodes=10, num_steps=4, height=6, width=6, seed=7)
        c = ds.build_dataset("seeds", num_episodes=10, num_steps=4, height=6, width=6, seed=8)
        for key in ds.REQUIRED_KEYS:
            np.testing.assert_array_equal(a["arrays"][key], b["arrays"][key])
        self.assertFalse(np.array_equal(a["arrays"]["grids"], c["arrays"]["grids"]))

    def test_validation_catches_broken_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = ds.generate_dataset("game_of_life", out_dir=tmp, num_episodes=10,
                                         num_steps=4, height=6, width=6)
            arrays = ds.load_dataset(folder)["arrays"]
            arrays["grids"] = arrays["grids"].astype(np.int64)
            np.savez_compressed(Path(folder) / "dataset.npz", **arrays)
            with self.assertRaises(AssertionError):
                ds.validate_dataset(folder, verbose=False)


if __name__ == "__main__":
    unittest.main()
