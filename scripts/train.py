"""Train SAC (or PPO) on A1Env. Logs to runs/<run_name>/; always p.DIRECT and CPU.

Examples:
  Stage 4 walker        --v-cmd 0.5 --push-speed 0 --steps 300000 --run-name walk
  Speed-conditioned     --v-cmd 0 0.8 --cmd-interval 3 8 --steps 500000
  Continue a run        --resume runs/walk --steps 500000
  Fine-tune a model     --init-from runs/walk --v-cmd 0.5 --push-speed 1.1
  Change a hyperparam   --hp learning_rate=1e-4 --hp batch_size=512
"""

import argparse
import ast
from pathlib import Path

from quadruped.cli import add_env_args, env_kwargs_from_args
from quadruped.evaluation import DEFAULT_PUSH_SPEED, DEFAULT_RESET_NOISE
from quadruped.training import TrainConfig, train


def parse_hparam(text: str) -> tuple[str, object]:
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value  # plain string, e.g. ent_coef=auto


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000, help="total env steps")
    add_env_args(parser, [0.0], DEFAULT_RESET_NOISE, DEFAULT_PUSH_SPEED)
    parser.add_argument("--n-envs", type=int, default=None, help="default: sac 1, ppo 8")
    parser.add_argument(
        "--vec-env",
        choices=["subproc", "dummy"],
        help="several envs: one process each (default, ~2x faster) or all in this process",
    )
    parser.add_argument(
        "--torch-threads", type=int, help="limit torch's CPU threads (for concurrent runs)"
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--hp",
        type=parse_hparam,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="SB3 algorithm argument, repeatable (e.g. --hp learning_rate=1e-4)",
    )
    parser.add_argument("--eval-every", type=int, default=25_000, help="env steps; 0 = off")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--init-from", help="run dir or model.zip to start from (fine-tune)")
    parser.add_argument(
        "--resume", type=Path, help="run dir to continue, with its own settings, up to --steps"
    )
    parser.add_argument(
        "--save-replay-buffer",
        action="store_true",
        help="SAC: also save the replay buffer (~100s of MB) so --resume continues exactly",
    )
    args = parser.parse_args()

    env_kwargs = env_kwargs_from_args(parser, args)
    config = TrainConfig(
        algo=args.algo,
        seed=args.seed,
        steps=args.steps,
        env=env_kwargs,
        n_envs=args.n_envs,
        run_name=args.run_name,
        hparams=dict(args.hp),
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        init_from=args.init_from,
        save_replay_buffer=args.save_replay_buffer,
        vec_env=args.vec_env,
        torch_threads=args.torch_threads,
    )
    try:
        train(config, resume=args.resume)
    except (FileExistsError, FileNotFoundError, ValueError) as err:
        parser.exit(1, f"error: {err}\n")


if __name__ == "__main__":
    main()
