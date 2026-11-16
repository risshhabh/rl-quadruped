"""Plot training curves for one run, or compare several, as a PNG.

One run: episode return and length, every reward term, and the periodic eval.
Several runs: one line per run. Use --x minutes to compare by wall-clock time.

Examples:
  One run        runs/walk                       -> runs/walk/training.png
  Comparison     runs/sac runs/ppo --x minutes --out docs/media/sac_vs_ppo.png
"""

import argparse
from pathlib import Path

from quadruped.plotting import plot_training
from quadruped.runs import RUNS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", type=Path, nargs="+", help="run directories")
    parser.add_argument("--x", choices=["steps", "minutes"], default="steps")
    parser.add_argument("--labels", nargs="+", help="names for the legend, one per run")
    parser.add_argument("--out", type=Path, help="default: <run>/training.png")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("--labels needs one name per run")
    for run_dir in args.runs:
        if not run_dir.is_dir():
            parser.exit(1, f"error: {run_dir} is not a run directory\n")

    default = args.runs[0] / "training.png" if len(args.runs) == 1 else RUNS_DIR / "comparison.png"
    try:
        print(f"wrote {plot_training(args.runs, args.out or default, args.x, args.labels)}")
    except ValueError as err:
        parser.exit(1, f"error: {err}\n")


if __name__ == "__main__":
    main()
