"""
Deliverable 3: generates the CNN / MLP dataset described in DATASET_CONTRACT.md.

    python generate_dataset.py                 # 3 automata, 1000 episodes, 16x16, T = 25
    python generate_dataset.py --ood           # + 40x40 size-generalization test sets
    python generate_dataset.py --automata game_of_life --episodes 200

Output: data/<automaton>/dataset.npz + metadata.json (and data/<automaton>_ood/ with --ood).
Every folder is checked with validate_dataset() before the script finishes.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from cellab import dataset as ds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--automata", nargs="+", default=list(ds.DEFAULT_AUTOMATA),
                        help="preset keys from cellab/rules/ (default: %(default)s)")
    parser.add_argument("--episodes", type=int, default=ds.DEFAULT_EPISODES, help="episodes per automaton (E)")
    parser.add_argument("--steps", type=int, default=ds.DEFAULT_STEPS, help="steps per episode (T); T + 1 frames")
    parser.add_argument("--size", type=int, default=ds.DEFAULT_SIZE, help="grid height = width")
    parser.add_argument("--seed", type=int, default=ds.DEFAULT_SEED)
    parser.add_argument("--densities", type=float, nargs="+", default=list(ds.DEFAULT_DENSITIES),
                        help="initial densities, spread evenly over the episodes")
    parser.add_argument("--boundary", choices=["toroidal", "fixed"], default="toroidal")
    parser.add_argument("--out", type=Path, default=Path("data"), help="output folder (default: data)")
    parser.add_argument("--ood", action="store_true",
                        help=f"also write <automaton>{ds.OOD_SUFFIX}: {ds.OOD_SIZE}x{ds.OOD_SIZE}, "
                             f"E = {ds.OOD_EPISODES}, T = {ds.OOD_STEPS}, all episodes in test (split = 2)")
    args = parser.parse_args()

    for i, automaton in enumerate(args.automata):
        jobs = [(automaton, dict(num_episodes=args.episodes, num_steps=args.steps,
                                 height=args.size, width=args.size))]
        if args.ood:
            jobs.append((automaton + ds.OOD_SUFFIX, dict(num_episodes=ds.OOD_EPISODES, num_steps=ds.OOD_STEPS,
                                                         height=ds.OOD_SIZE, width=ds.OOD_SIZE,
                                                         split_ratios=ds.OOD_SPLIT_RATIOS)))
        for j, (folder_name, sizes) in enumerate(jobs):
            start = time.perf_counter()
            folder = ds.generate_dataset(
                automaton, out_dir=args.out, folder_name=folder_name,
                # a different seed per automaton / per OOD set, all derived from --seed
                seed=args.seed + 1000 * i + j,
                densities=args.densities, boundary_mode=args.boundary, **sizes,
            )
            elapsed = time.perf_counter() - start
            size_kb = (folder / "dataset.npz").stat().st_size / 1024
            print(f"[{folder_name}] written to {folder} in {elapsed:.1f}s ({size_kb:.0f} KB)")
            ds.validate_dataset(folder)
            for line in ds.summarize(folder):
                print("   " + line)
            print()


if __name__ == "__main__":
    main()
