"""Evaluate a policy (zero, random, or a saved SB3 model) on A1Env."""

import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from quadruped.env import POLICY_DT, A1Env
from quadruped.robot import LEGS
from quadruped.runs import checkpoints, load_config, load_scalars, resolve_model
from quadruped.viewer import BLUE, INK, ORANGE, PANEL

# Eval perturbations for the Stage 3/4 exit checks (see ENV_SPEC "Perturbations").
DEFAULT_RESET_NOISE = 0.1
DEFAULT_PUSH_SPEED = 1.1  # zero action survives 10/10 at 1.0, 1/10 at 1.1

BASELINES = ("zero", "random")
GIF_COLORS = 160
Policy = Callable[[np.ndarray], np.ndarray]


def load_policy(name: str, env: A1Env, seed: int) -> Policy:
    """`name` is "zero", "random", a model .zip, or a run directory."""
    if name == "zero":
        return lambda obs: np.zeros(12, dtype=np.float32)
    if name == "random":
        env.action_space.seed(seed)
        return lambda obs: env.action_space.sample()
    from stable_baselines3 import PPO, SAC

    path = resolve_model(name)
    algo = PPO if load_config(path).get("algo", "sac") == "ppo" else SAC
    model = algo.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def run_episode(
    env: A1Env,
    policy: Policy,
    seed: int,
    v_cmd_schedule: list[tuple[float, float]] | None = None,
    keep_trace: bool = False,
    on_step: Callable[[], None] | None = None,
    max_steps: int | None = None,
    heading_schedule: list[tuple[float, float]] | None = None,
) -> dict:
    """Roll out one episode and measure it. keep_trace adds per-step arrays under "trace"."""
    options = {}
    if v_cmd_schedule:
        options["v_cmd_schedule"] = v_cmd_schedule
    if heading_schedule:
        options["heading_schedule"] = heading_schedule
    obs, _ = env.reset(seed=seed, options=options)
    x0, y0 = env.robot.base_position()[:2]
    ret, done, terminated = 0.0, False, False
    term_sums = defaultdict(float)
    rows = defaultdict(list)
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        ret += reward
        for k, v in info["reward_terms"].items():
            term_sums[k] += v
        for key in ("forward_speed", "v_cmd", "foot_contacts", "pushed", "yaw", "heading_cmd"):
            rows[key].append(info[key])
        rows["pos"].append(info["base_pos"])
        if on_step is not None:
            on_step()
        done = terminated or truncated or (max_steps is not None and len(rows["pos"]) >= max_steps)

    steps = len(rows["pos"])
    duration = steps * POLICY_DT
    speed = np.array(rows["forward_speed"])
    v_cmd = np.array(rows["v_cmd"])
    contacts = np.array(rows["foot_contacts"])
    pos = np.array(rows["pos"])
    touchdowns = np.sum(~contacts[:-1] & contacts[1:])
    yaw, heading_cmd = np.array(rows["yaw"]), np.array(rows["heading_cmd"])
    heading_error = np.arctan2(np.sin(heading_cmd - yaw), np.cos(heading_cmd - yaw))
    episode = {
        "seed": seed,
        "return": float(ret),
        "length": steps,
        "fell": bool(terminated),
        "world_speed": float((pos[-1, 0] - x0) / duration),  # progress along world x
        "forward_speed": float(speed.mean()),  # body frame: what v_cmd asks for
        "v_cmd": float(v_cmd.mean()),
        "speed_rmse": float(np.sqrt(np.mean((speed - v_cmd) ** 2))),
        "y_drift": float(abs(pos[-1, 1] - y0)),
        "yaw_deg": float(abs(np.degrees(rows["yaw"][-1]))),
        # Mean angle between the heading and its target (0 = the +x axis unless scripted).
        "heading_error_deg": float(np.degrees(np.abs(heading_error)).mean()),
        "duty_factor": float(contacts.mean()),  # fraction of the time a foot is down
        "leg_duty": [float(d) for d in contacts.mean(axis=0)],  # per leg: FR, FL, RR, RL
        "stride_hz": float(touchdowns / 4 / duration),  # touchdowns per foot per second
        "term_sums": dict(term_sums),
    }
    if keep_trace:
        episode["trace"] = {
            "t": (np.arange(steps) + 1) * POLICY_DT,
            "forward_speed": speed,
            "v_cmd": v_cmd,
            "height": pos[:, 2],
            "x": pos[:, 0],
            "y": pos[:, 1],
            "yaw": yaw,
            "heading_cmd": heading_cmd,
            "foot_contacts": contacts,
            "pushed": np.array(rows["pushed"]),
            "standing_height": env.robot.standing_height,
            "fell": bool(terminated),
        }
    return episode


def summarize(policy_name: str, env_kwargs: dict, episodes: list[dict]) -> dict:
    """Aggregate episodes into the dict stored in eval.json."""
    n = len(episodes)

    def mean(key: str) -> float:
        return float(np.mean([e[key] for e in episodes]))

    total_steps = sum(e["length"] for e in episodes)
    term_sums = defaultdict(float)
    for episode in episodes:
        for k, v in episode["term_sums"].items():
            term_sums[k] += v
    falls = sum(e["fell"] for e in episodes)
    mean_leg_duty = np.mean([e["leg_duty"] for e in episodes], axis=0).tolist()
    return {
        "policy": policy_name,
        "episodes": n,
        "env": env_kwargs,
        "mean_return": mean("return"),
        "std_return": float(np.std([e["return"] for e in episodes])),
        "mean_length": mean("length"),
        "falls": falls,
        "survived": n - falls,
        "mean_speed": mean("world_speed"),  # m/s along world x
        "mean_forward_speed": mean("forward_speed"),  # m/s along the body's x axis
        "mean_v_cmd": mean("v_cmd"),
        "speed_rmse": mean("speed_rmse"),
        "mean_abs_y_drift": mean("y_drift"),  # m, sideways at episode end
        "mean_abs_yaw_deg": mean("yaw_deg"),  # heading at episode end
        "mean_heading_error_deg": mean("heading_error_deg"),  # average over the episode
        "duty_factor": mean("duty_factor"),
        "leg_duty": {leg: mean_leg_duty[i] for i, leg in enumerate(LEGS)},
        "stride_hz": mean("stride_hz"),
        "reward_terms_per_step": {k: v / total_steps for k, v in term_sums.items()},
        "per_episode": [
            {k: v for k, v in e.items() if k not in ("term_sums", "trace")} for e in episodes
        ],
    }


def evaluate(
    policy: str | Policy,
    episodes: int,
    seed: int,
    env_kwargs: dict,
    gui: bool = False,
    v_cmd_schedule: list[tuple[float, float]] | None = None,
    policy_name: str | None = None,
    heading_schedule: list[tuple[float, float]] | None = None,
) -> dict:
    """Run `episodes` episodes with seeds seed, seed+1, ... and return the summary.

    `policy` is a name for load_policy() or an obs -> action function (used during training).
    """
    env = A1Env(render_mode="human" if gui else None, **env_kwargs)
    try:
        act = load_policy(policy, env, seed) if isinstance(policy, str) else policy
        on_step = (lambda: time.sleep(POLICY_DT)) if gui else None  # real-time playback
        results = [
            run_episode(
                env,
                act,
                seed + ep,
                v_cmd_schedule,
                on_step=on_step,
                heading_schedule=heading_schedule,
            )
            for ep in range(episodes)
        ]
    finally:
        env.close()
    name = policy_name or (policy if isinstance(policy, str) else "policy")
    return summarize(name, env_kwargs, results)


def trace_episode(
    policy: str,
    seed: int,
    env_kwargs: dict,
    v_cmd_schedule: list[tuple[float, float]] | None = None,
    gif: Path | None = None,
    seconds: float | None = None,
    frame_every: int = 2,
    heading_schedule: list[tuple[float, float]] | None = None,
) -> dict:
    """One episode with per-step traces (for plot_rollout); `gif` also records a video.

    Frames come from PyBullet's software renderer, so no window is needed.
    """
    env = A1Env(render_mode="rgb_array" if gif else None, **env_kwargs)
    frames = []

    def grab_frame() -> None:
        if env.steps % frame_every == 0:
            frames.append(env.render())

    try:
        episode = run_episode(
            env,
            load_policy(policy, env, seed),
            seed,
            v_cmd_schedule,
            keep_trace=True,
            on_step=grab_frame if gif else None,
            max_steps=None if seconds is None else round(seconds / POLICY_DT),
            heading_schedule=heading_schedule,
        )
    finally:
        env.close()
    if gif:
        save_gif(frames, Path(gif), fps=1 / (POLICY_DT * frame_every))
    return episode


def save_gif(frames: list[np.ndarray], path: Path, fps: float) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    # One palette for the whole clip keeps colors steady and the file small. It is built from
    # frames spread over the clip, so the HUD's accent colors get their own entries.
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 4).astype(int)]
    width = frames[0].shape[1]
    # The HUD's accents cover few pixels; give each a band so the palette keeps them exact.
    accents = [np.full((24, width, 3), c, dtype=np.uint8) for c in (BLUE, ORANGE, INK, PANEL)]
    source = Image.fromarray(np.concatenate(picks + accents))
    palette = source.quantize(GIF_COLORS, dither=Image.Dither.NONE)
    images = [
        Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames
    ]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )


def sweep(
    policy: str, param: str, values: list[float], episodes: int, seed: int, env_kwargs: dict
) -> list[dict]:
    """Evaluate one policy at each value of one env setting (e.g. v_cmd or push_speed)."""
    return [evaluate(policy, episodes, seed, {**env_kwargs, param: v}) for v in values]


def backfill_eval_history(
    run_dir: Path, env_kwargs: dict, episodes: int = 5, seed: int = 5_000
) -> list[dict]:
    """Evaluate every checkpoint of a run: the learning curve for runs trained before
    train.py had a periodic eval. Same shape as the eval_history.json written in training."""
    scalars = load_scalars(run_dir).get("rollout/ep_rew_mean")
    history = []
    for steps, path in checkpoints(run_dir):
        res = evaluate(str(path), episodes, seed, env_kwargs)
        minutes = (
            None if scalars is None else np.interp(steps, scalars["steps"], scalars["minutes"])
        )
        history.append(
            {
                "steps": steps,
                "minutes": None if minutes is None else float(minutes),
                "mean_return": res["mean_return"],
                "survival_rate": res["survived"] / res["episodes"],
                "mean_forward_speed": res["mean_forward_speed"],
                "mean_v_cmd": res["mean_v_cmd"],
                "speed_rmse": res["speed_rmse"],
            }
        )
    return history


def format_result(res: dict, label: str | None = None) -> str:
    """One-line summary of an evaluate() result."""
    return (
        f"{label or res['policy']}: return {res['mean_return']:7.1f} +/- {res['std_return']:5.1f}  "
        f"survived {res['survived']}/{res['episodes']}  "
        f"forward {res['mean_forward_speed']:+.3f} m/s (cmd {res['mean_v_cmd']:.2f})  "
        f"world-x {res['mean_speed']:+.3f} m/s  "
        f"y-drift {res['mean_abs_y_drift']:.2f} m  "
        f"off heading {res['mean_heading_error_deg']:.0f} deg"
    )
