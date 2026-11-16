"""Evaluate one or more policies across values of one env setting, e.g. speed or push strength.

Every policy is run in the same env on the same seeds: the Stage 3 perturbation defaults
(reset noise 0.1 rad, pushes 1.1 m/s), changed by the environment flags, with --param swept.

Examples:
  Speed tracking   --policy runs/cmd --param v_cmd --values 0 0.2 0.4 0.6 0.8 --push-speed 0
  Push robustness  --policy runs/walk runs/robust zero --param push_speed --values 0 0.5 1 1.5
"""

import argparse
import json
from pathlib import Path

from quadruped.cli import add_env_args, env_kwargs_from_args
from quadruped.evaluation import BASELINES, DEFAULT_PUSH_SPEED, DEFAULT_RESET_NOISE, sweep
from quadruped.runs import find_run_dir, resolve_model

PARAMS = ("v_cmd", "push_speed", "reset_noise")


def label(policy: str) -> str:
    if policy in BASELINES:
        return f"{policy} action"
    run_dir = find_run_dir(resolve_model(policy))
    return run_dir.name if run_dir else Path(policy).stem


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", nargs="+", required=True, help="zero | random | run | .zip")
    parser.add_argument("--param", choices=PARAMS, required=True)
    parser.add_argument("--values", type=float, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--labels", nargs="+", help="names for the plot, one per policy")
    add_env_args(parser, [0.0], DEFAULT_RESET_NOISE, DEFAULT_PUSH_SPEED)
    parser.add_argument("--plot", type=Path, help="PNG: speed and survival against --param")
    parser.add_argument("--out", type=Path, help="write results JSON here")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.policy):
        parser.error("--labels needs one name per policy")

    env_kwargs = env_kwargs_from_args(parser, args)
    print(f"env: {env_kwargs}, sweeping {args.param} over {args.values}")
    results = {}
    try:
        labels = args.labels or [label(policy) for policy in args.policy]
        for name, policy in zip(labels, args.policy, strict=True):
            results[name] = sweep(
                policy, args.param, args.values, args.episodes, args.seed, env_kwargs
            )
            print(f"\n{name}")
            print(f"  {args.param:>11}  survived  forward m/s  speed RMSE   return")
            for value, res in zip(args.values, results[name], strict=True):
                print(
                    f"  {value:11.2f}  {res['survived']:>5}/{res['episodes']:<2}  "
                    f"{res['mean_forward_speed']:+11.3f}  {res['speed_rmse']:10.3f}  "
                    f"{res['mean_return']:7.1f}"
                )
    except FileNotFoundError as err:
        parser.exit(1, f"error: {err}\n")

    if args.plot:
        from quadruped.plotting import plot_sweep

        print(f"\nwrote {plot_sweep(args.param, args.values, results, args.plot)}")
    if args.out:
        payload = {"param": args.param, "values": args.values, "env": env_kwargs, **results}
        args.out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
