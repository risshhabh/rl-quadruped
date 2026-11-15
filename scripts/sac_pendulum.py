"""Stage 1: SAC on Pendulum-v1. Exit check: mean eval return > -250 (random policy ~ -1200)."""

import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

PASS_THRESHOLD = -250.0


def random_return(seed: int, episodes: int = 10) -> float:
    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)
    returns = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            _, r, terminated, truncated, _ = env.step(env.action_space.sample())
            total += r
            done = terminated or truncated
        returns.append(total)
    return float(np.mean(returns))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20_000)
    args = parser.parse_args()

    run_id = f"{time.strftime('%Y%m%d-%H%M')}_sac_pendulum_s{args.seed}"
    run_dir = Path("runs") / run_id
    print(f"run: {run_dir}")
    print(f"random policy mean return: {random_return(args.seed):.1f}")

    model = SAC(
        "MlpPolicy",
        gym.make("Pendulum-v1"),
        seed=args.seed,
        device="cpu",
        tensorboard_log=str(run_dir),
        verbose=0,
    )
    start = time.time()
    model.learn(total_timesteps=args.steps, progress_bar=False)
    print(f"trained {args.steps} steps in {time.time() - start:.0f} s")
    model.save(run_dir / "model")

    eval_env = Monitor(gym.make("Pendulum-v1"))  # records true episode returns/lengths
    eval_env.reset(seed=args.seed + 1000)
    mean, std = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    print(f"SAC mean return over 10 episodes: {mean:.1f} +/- {std:.1f}")
    print("PASS" if mean > PASS_THRESHOLD else "FAIL", f"(threshold {PASS_THRESHOLD})")


if __name__ == "__main__":
    main()
