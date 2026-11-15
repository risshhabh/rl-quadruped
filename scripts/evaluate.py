"""Evaluate a policy (zero, random, or a saved SB3 model) on A1Env. GUI only with --gui."""

import argparse
import json
from pathlib import Path

from quadruped.evaluation import DEFAULT_PUSH_SPEED, DEFAULT_RESET_NOISE, evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="zero", help="zero | random | path/to/model.zip")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--v-cmd", type=float, default=0.0)
    parser.add_argument("--reset-noise", type=float, default=DEFAULT_RESET_NOISE)
    parser.add_argument("--push-speed", type=float, default=DEFAULT_PUSH_SPEED)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--out", type=Path, help="write results JSON here")
    args = parser.parse_args()

    env_kwargs = {
        "v_cmd": args.v_cmd,
        "reset_noise": args.reset_noise,
        "push_speed": args.push_speed,
    }
    res = evaluate(args.policy, args.episodes, args.seed, env_kwargs, args.gui)
    print(
        f"{res['policy']}: return {res['mean_return']:.1f} +/- {res['std_return']:.1f}  "
        f"survived {res['survived']}/{res['episodes']}  len {res['mean_length']:.0f}  "
        f"speed {res['mean_speed']:+.3f} m/s  "
        f"y-drift {res['mean_abs_y_drift']:.2f} m  yaw {res['mean_abs_yaw_deg']:.0f} deg"
    )
    print("  per-step terms:", {k: round(v, 4) for k, v in res["reward_terms_per_step"].items()})
    if args.out:
        args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
