"""Train SAC (or PPO) on A1Env. Logs to runs/<run_name>/; always p.DIRECT and CPU."""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from quadruped.env import A1Env
from quadruped.evaluation import DEFAULT_PUSH_SPEED, DEFAULT_RESET_NOISE, evaluate


class RewardTermsCallback(BaseCallback):
    """Log the mean of every info['reward_terms'] entry to TensorBoard."""

    def __init__(self, every: int = 1000):
        super().__init__()
        self.every = every
        self.sums: dict[str, float] = defaultdict(float)
        self.count = 0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            for k, v in info["reward_terms"].items():
                self.sums[k] += v
            self.count += 1
        if self.n_calls % self.every == 0 and self.count:
            for k, v in self.sums.items():
                self.logger.record(f"reward_terms/{k}", v / self.count)
            self.sums.clear()
            self.count = 0
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--v-cmd", type=float, default=0.0)
    parser.add_argument("--reset-noise", type=float, default=DEFAULT_RESET_NOISE)
    parser.add_argument("--push-speed", type=float, default=DEFAULT_PUSH_SPEED)
    parser.add_argument("--n-envs", type=int, default=None, help="default: sac 1, ppo 8")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    n_envs = args.n_envs or (8 if args.algo == "ppo" else 1)
    run_name = args.run_name or f"{time.strftime('%Y%m%d-%H%M')}_{args.algo}_s{args.seed}"
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    env_kwargs = {
        "v_cmd": args.v_cmd,
        "reset_noise": args.reset_noise,
        "push_speed": args.push_speed,
    }
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "n_envs": n_envs}, indent=2))

    env = make_vec_env(A1Env, n_envs=n_envs, seed=args.seed, env_kwargs=env_kwargs)
    algo = SAC if args.algo == "sac" else PPO
    model = algo("MlpPolicy", env, seed=args.seed, device="cpu", tensorboard_log=str(run_dir))
    callbacks = [
        RewardTermsCallback(),
        CheckpointCallback(max(50_000 // n_envs, 1), str(run_dir / "checkpoints")),
    ]
    print(f"run: {run_dir}  env: {env_kwargs}")
    start = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name="tb")
    print(f"trained {args.steps} steps in {(time.time() - start) / 60:.1f} min")
    model.save(run_dir / "model")
    env.close()

    results = {}
    for name in ("zero", "random", str(run_dir / "model.zip")):
        res = evaluate(name, 10, 10_000, env_kwargs)
        results["policy" if name.endswith(".zip") else name] = res
        print(
            f"eval {Path(name).stem:6s}: return {res['mean_return']:7.1f} +/- "
            f"{res['std_return']:5.1f}  survived {res['survived']}/10  "
            f"speed {res['mean_speed']:+.3f} m/s  "
            f"y-drift {res['mean_abs_y_drift']:.2f} m  yaw {res['mean_abs_yaw_deg']:.0f} deg"
        )
    (run_dir / "eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
