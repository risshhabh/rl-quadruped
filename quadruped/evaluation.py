"""Evaluate a policy (zero, random, or a saved SB3 model) on A1Env."""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from quadruped.env import POLICY_DT, A1Env

# Eval perturbations for the Stage 3/4 exit checks (see ENV_SPEC "Perturbations").
DEFAULT_RESET_NOISE = 0.1
DEFAULT_PUSH_SPEED = 1.1  # zero action survives 10/10 at 1.0, 1/10 at 1.1


def load_policy(name: str, env: A1Env, seed: int):
    if name == "zero":
        return lambda obs: np.zeros(12, dtype=np.float32)
    if name == "random":
        env.action_space.seed(seed)
        return lambda obs: env.action_space.sample()
    from stable_baselines3 import PPO, SAC

    config = Path(name).parent / "config.json"
    algo_name = json.loads(config.read_text())["algo"] if config.exists() else "sac"
    algo = PPO if algo_name == "ppo" else SAC
    model = algo.load(name, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate(policy_name: str, episodes: int, seed: int, env_kwargs: dict, gui: bool = False):
    env = A1Env(render_mode="human" if gui else None, **env_kwargs)
    policy = load_policy(policy_name, env, seed)
    returns, lengths, speeds, falls = [], [], [], 0
    y_drifts, yaws = [], []
    term_sums = defaultdict(float)
    total_steps = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        x0, y0 = env.robot.base_position()[:2]
        ret, done, steps = 0.0, False, 0
        while not done:
            obs, r, terminated, truncated, info = env.step(policy(obs))
            if gui:
                time.sleep(POLICY_DT)  # real-time playback
            ret += r
            steps += 1
            for k, v in info["reward_terms"].items():
                term_sums[k] += v
            done = terminated or truncated
        falls += terminated
        returns.append(ret)
        lengths.append(steps)
        speeds.append((info["base_pos"][0] - x0) / (steps * POLICY_DT))
        y_drifts.append(abs(info["base_pos"][1] - y0))
        orn = env.bc.getBasePositionAndOrientation(env.robot.id)[1]
        yaws.append(abs(np.degrees(env.bc.getEulerFromQuaternion(orn)[2])))
        total_steps += steps
    env.close()
    return {
        "policy": policy_name,
        "episodes": episodes,
        "env": env_kwargs,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "falls": int(falls),
        "survived": episodes - int(falls),
        "mean_speed": float(np.mean(speeds)),
        "mean_abs_y_drift": float(np.mean(y_drifts)),  # m, sideways at episode end
        "mean_abs_yaw_deg": float(np.mean(yaws)),  # heading at episode end
        "reward_terms_per_step": {k: v / total_steps for k, v in term_sums.items()},
    }
