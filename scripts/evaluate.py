"""Evaluate a policy on A1Env: summary numbers, and optionally a plot or GIF of one episode.

--policy is `zero` (hold the standing pose), `random`, a run directory, or a model .zip.
A trained model is evaluated in the env it was trained in (from its run's config.json)
unless you override it with the environment flags. The baselines default to the Stage 3
perturbations (v_cmd 0, reset noise 0.1 rad, pushes 1.1 m/s).

Examples:
  Watch it walk          --policy runs/walk --gui
  Robustness check       --policy runs/walk --push-speed 1.1 --episodes 20 --seed 20000
  Scripted speed changes --policy runs/walk --schedule 0:0,4:0.5,10:0.8,15:0.2 --plot demo.png
  Record a GIF           --policy runs/walk --record walk.gif --record-seconds 8 --episodes 0
  Backfill a curve       --policy runs/walk --checkpoints
"""

import argparse
import json
import math
from pathlib import Path

from quadruped.cli import add_env_args, env_kwargs_from_args, parse_schedule
from quadruped.evaluation import (
    BASELINES,
    DEFAULT_PUSH_SPEED,
    DEFAULT_RESET_NOISE,
    backfill_eval_history,
    evaluate,
    format_result,
    trace_episode,
)
from quadruped.runs import env_kwargs_from_config, find_run_dir, load_config, resolve_model

BASELINE_ENV = {
    "v_cmd": 0.0,
    "reset_noise": DEFAULT_RESET_NOISE,
    "push_speed": DEFAULT_PUSH_SPEED,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", default="zero", help="zero | random | run dir | model.zip")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10, help="0 = only --plot / --record")
    add_env_args(parser)
    parser.add_argument(
        "--schedule",
        type=parse_schedule,
        metavar="T:V,...",
        help="scripted speed command: TIME:SPEED pairs, e.g. 0:0,4:0.5,10:0.8",
    )
    parser.add_argument(
        "--heading-schedule",
        type=parse_schedule,
        metavar="T:DEG,...",
        help="scripted heading target in degrees (heading-hold models), e.g. 0:0,8:45",
    )
    parser.add_argument("--gui", action="store_true", help="watch in the PyBullet window")
    parser.add_argument("--out", type=Path, help="write results JSON here")
    parser.add_argument("--plot", type=Path, help="PNG of one episode: speed, height, gait, path")
    parser.add_argument("--record", type=Path, help="GIF of one episode (no window needed)")
    parser.add_argument("--record-seconds", type=float, help="stop the plot/GIF episode early")
    parser.add_argument(
        "--record-every", type=int, default=2, help="GIF: keep every Nth step (2 = 25 fps)"
    )
    parser.add_argument(
        "--checkpoints",
        action="store_true",
        help="evaluate every checkpoint of the run and write its eval_history.json",
    )
    args = parser.parse_args()

    try:
        if args.policy in BASELINES:
            base = BASELINE_ENV
        else:
            model_path = resolve_model(args.policy)
            base = {**BASELINE_ENV, **env_kwargs_from_config(load_config(model_path))}
    except FileNotFoundError as err:
        parser.exit(1, f"error: {err}\n")
    env_kwargs = env_kwargs_from_args(parser, args, base)
    print(f"env: {env_kwargs}")

    if args.checkpoints:
        run_dir = None if args.policy in BASELINES else find_run_dir(model_path)
        if run_dir is None:
            parser.error("--checkpoints needs --policy to be a run directory")
        history = backfill_eval_history(run_dir, env_kwargs)
        for h in history:
            print(
                f"{h['steps']:>8d} steps: return {h['mean_return']:7.1f}  "
                f"survived {h['survival_rate']:.0%}  forward {h['mean_forward_speed']:+.3f} m/s"
            )
        out = args.out or run_dir / "eval_history.json"
        if out.exists() and not args.out:
            parser.exit(1, f"error: {out} already exists; pass --out to write elsewhere\n")
        out.write_text(json.dumps(history, indent=2))
        print(f"wrote {out}")
        return

    heading = [(t, math.radians(deg)) for t, deg in args.heading_schedule or []]
    if heading and not env_kwargs.get("heading_hold"):
        parser.error("--heading-schedule needs a model trained with --heading-hold")
    if args.plot or args.record:
        episode = trace_episode(
            args.policy,
            args.seed,
            env_kwargs,
            args.schedule,
            args.record,
            args.record_seconds,
            frame_every=args.record_every,
            heading_schedule=heading,
        )
        outcome = "fell" if episode["fell"] else "survived"
        print(
            f"episode seed {args.seed}: {episode['length']} steps, {outcome}, "
            f"forward {episode['forward_speed']:+.3f} m/s, "
            f"stride {episode['stride_hz']:.1f} Hz, duty factor {episode['duty_factor']:.2f}"
        )
        if args.record:
            print(f"wrote {args.record}")
        if args.plot:
            from quadruped.plotting import plot_rollout

            title = f"{args.policy}  (seed {args.seed}, push {env_kwargs['push_speed']} m/s)"
            print(f"wrote {plot_rollout(episode['trace'], args.plot, title)}")

    if args.episodes > 0:
        res = evaluate(
            args.policy,
            args.episodes,
            args.seed,
            env_kwargs,
            args.gui,
            args.schedule,
            heading_schedule=heading,
        )
        print(format_result(res))
        print(f"  speed RMSE {res['speed_rmse']:.3f} m/s  len {res['mean_length']:.0f}")
        legs = "  ".join(f"{leg} {duty:.2f}" for leg, duty in res["leg_duty"].items())
        print(f"  gait: stride {res['stride_hz']:.1f} Hz, time on the ground per foot: {legs}")
        terms = {k: round(v, 4) for k, v in res["reward_terms_per_step"].items()}
        print(f"  per-step terms: {terms}")
        if args.out:
            args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
