"""Table of every run under runs/: what it trained on and how the final eval came out."""

import argparse
from pathlib import Path

from quadruped.runs import RUNS_DIR, list_runs


def describe_env(env: dict) -> str:
    v_cmd = env.get("v_cmd", 0.0)
    cmd = f"{v_cmd[0]:g}-{v_cmd[1]:g}" if isinstance(v_cmd, list) else f"{v_cmd:g}"
    parts = [f"v_cmd {cmd}", f"push {env.get('push_speed', 0.0):g}"]
    if env.get("heading_hold"):
        parts.append("heading")
    if env.get("randomize_physics"):
        parts.append("physics rand")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args()
    if not args.runs_dir.is_dir():
        parser.exit(1, f"error: no directory {args.runs_dir}\n")

    rows = list_runs(args.runs_dir)
    if not rows:
        print(f"no runs with a config.json under {args.runs_dir}")
        return
    width = max(len(r["run"]) for r in rows)
    header = (
        f"{'run':{width}}  algo  {'steps':>8}  {'trained on':32}  survived  "
        f"{'speed m/s':>9}  {'return':>7}  held-out"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        line = f"{r['run']:{width}}  {r['algo']:4}  {r['steps'] or 0:>8}  "
        line += f"{describe_env(r['env']):32}  "
        policy, heldout = r.get("policy"), r.get("heldout")
        if policy:
            # Runs from Stages 3-4 only recorded world-x speed.
            speed = policy.get("mean_forward_speed", policy["mean_speed"])
            survived = f"{policy['survived']}/{policy['episodes']}"
            line += f"{survived:>8}  {speed:>+9.3f}  {policy['mean_return']:>7.1f}  "
            line += f"{heldout['survived']}/{heldout['episodes']}" if heldout else "-"
        else:
            line += r["status"]
        print(line)


if __name__ == "__main__":
    main()
