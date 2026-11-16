"""Training loop behind scripts/train.py: SAC or PPO on A1Env, always p.DIRECT and CPU.

Besides the model it writes everything needed to judge and continue a run: config.json,
checkpoints, a periodic deterministic eval (eval_history.json, best_model.zip, TensorBoard
`eval/*`), and a final eval against the zero and random baselines (eval.json).
"""

import json
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from quadruped.env import A1Env
from quadruped.evaluation import BASELINES, evaluate, format_result
from quadruped.runs import (
    RUNS_DIR,
    checkpoints,
    env_kwargs_from_config,
    load_config,
    resolve_model,
)

ALGOS = {"sac": SAC, "ppo": PPO}
CHECKPOINT_EVERY = 50_000
PERIODIC_EVAL_SEED = 5_000  # training uses `seed`, the final eval 10_000, held-out 20_000
FINAL_EVAL_SEED, FINAL_EVAL_EPISODES = 10_000, 10
HELDOUT_SEED, HELDOUT_EPISODES = 20_000, 20
REFILL_STEPS = 10_000  # SAC resumed without its replay buffer collects this much first


@dataclass
class TrainConfig:
    algo: str = "sac"
    seed: int = 0
    steps: int = 100_000  # total env steps; when resuming, the new total
    env: dict = field(default_factory=dict)  # A1Env kwargs
    n_envs: int | None = None  # default: sac 1, ppo 8
    run_name: str | None = None
    hparams: dict = field(default_factory=dict)  # passed to the SB3 algorithm
    eval_every: int = 25_000  # 0 turns the periodic eval off
    eval_episodes: int = 5
    init_from: str | None = None  # start from another run's weights (fine-tuning)
    vec_env: str | None = None  # "subproc" or "dummy"; default: subproc when n_envs > 1
    torch_threads: int | None = None  # default: torch's choice (all performance cores)
    save_replay_buffer: bool = False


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


class PeriodicEvalCallback(BaseCallback):
    """Every `every` env steps: deterministic eval on fixed seeds, in a separate env.

    Training curves come from the exploring policy and the reward; this reports the metric we
    care about (survival, forward speed) for the policy we'd actually deploy.
    """

    def __init__(self, run_dir: Path, env_kwargs: dict, every: int, episodes: int):
        super().__init__()
        self.run_dir, self.env_kwargs = run_dir, env_kwargs
        self.every, self.episodes = every, episodes
        self.history_path = run_dir / "eval_history.json"
        self.history = (
            json.loads(self.history_path.read_text()) if self.history_path.exists() else []
        )
        self.best = max((h["mean_return"] for h in self.history), default=-np.inf)
        self.next_eval = 0
        self.start_time = time.time()
        self.eval_seconds = 0.0  # not training time: left out of "minutes"
        self.minutes_before = self.history[-1]["minutes"] if self.history else 0.0

    def _on_training_start(self) -> None:
        self.next_eval = (self.num_timesteps // self.every + 1) * self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.run_eval()
        return True

    def run_eval(self) -> None:
        eval_start = time.time()
        res = evaluate(
            lambda obs: self.model.predict(obs, deterministic=True)[0],
            self.episodes,
            PERIODIC_EVAL_SEED,
            self.env_kwargs,
        )
        self.eval_seconds += time.time() - eval_start
        training_seconds = time.time() - self.start_time - self.eval_seconds
        entry = {
            "steps": int(self.num_timesteps),
            "minutes": self.minutes_before + training_seconds / 60,
            "mean_return": res["mean_return"],
            "survival_rate": res["survived"] / res["episodes"],
            "mean_forward_speed": res["mean_forward_speed"],
            "mean_v_cmd": res["mean_v_cmd"],
            "speed_rmse": res["speed_rmse"],
        }
        self.history.append(entry)
        self.history_path.write_text(json.dumps(self.history, indent=2))
        self.logger.record("eval/return", entry["mean_return"])
        self.logger.record("eval/survival_rate", entry["survival_rate"])
        self.logger.record("eval/forward_speed", entry["mean_forward_speed"])
        self.logger.record("eval/v_cmd", entry["mean_v_cmd"])
        self.logger.record("eval/speed_rmse", entry["speed_rmse"])
        is_best = entry["mean_return"] > self.best
        if is_best:
            self.best = entry["mean_return"]
            self.model.save(self.run_dir / "best_model")
        print(
            f"[{entry['steps']:>8d} steps {entry['minutes']:6.1f} min] eval return "
            f"{entry['mean_return']:7.1f}  survived {res['survived']}/{res['episodes']}  "
            f"forward {entry['mean_forward_speed']:+.3f} m/s (cmd {entry['mean_v_cmd']:.2f})"
            f"{'  <- best so far' if is_best else ''}",
            flush=True,
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit() -> str | None:
    """Current commit, with "+dirty" if the working tree has uncommitted changes."""

    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = run("git", "rev-parse", "--short", "HEAD")
        dirty = run("git", "status", "--porcelain", "--untracked-files=no")
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def versions() -> dict:
    import gymnasium
    import stable_baselines3

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
    }


def make_env(config: TrainConfig, n_envs: int):
    # One process per env is ~2x faster for 8 envs, but takes 8 cores: pick "dummy" (all envs
    # in this process) when several runs share the machine.
    kind = config.vec_env or ("subproc" if n_envs > 1 else "dummy")
    vec_cls = SubprocVecEnv if kind == "subproc" else DummyVecEnv
    return make_vec_env(
        A1Env, n_envs=n_envs, seed=config.seed, env_kwargs=config.env, vec_env_cls=vec_cls
    )


def grow_observation(source, model) -> None:
    """Copy `source`'s weights into `model`, whose observation has extra entries at the end.

    Every first-layer weight gets zero columns for the new entries, so the grown model starts
    out acting (and valuing) exactly like the source and then learns to use the new inputs.
    """
    old_obs, new_obs = source.observation_space.shape[0], model.observation_space.shape[0]
    extra = new_obs - old_obs
    if extra < 0:
        raise ValueError(f"can't start a {new_obs}-D policy from a {old_obs}-D one")
    target = model.policy.state_dict()
    if target.keys() != source.policy.state_dict().keys():
        raise ValueError("can't grow the observation between different network architectures")
    for name, weights in source.policy.state_dict().items():
        if weights.shape == target[name].shape:
            target[name] = weights.clone()
        elif weights.dim() == 2 and weights.shape[1] + extra == target[name].shape[1]:
            # Inputs are [observation, (action for critics)]: insert zeros after the observation.
            grown = torch.zeros_like(target[name])
            grown[:, :old_obs] = weights[:, :old_obs]
            grown[:, new_obs:] = weights[:, old_obs:]
            target[name] = grown
        else:
            raise ValueError(f"can't grow {name}: {tuple(weights.shape)} -> {target[name].shape}")
    model.policy.load_state_dict(target)
    if getattr(source, "log_ent_coef", None) is not None:  # SAC's learned temperature
        model.log_ent_coef.data.copy_(source.log_ent_coef.data)


def collect_without_training(model, steps: int, callbacks: list, fresh_log: bool) -> None:
    """Fill SAC's empty replay buffer with the current policy's experience before updating.

    Updating from a handful of transitions would fit the critic to them and wreck the policy.
    """
    gradient_steps, model.gradient_steps = model.gradient_steps, 0
    try:
        model.learn(steps, callback=callbacks, tb_log_name="tb", reset_num_timesteps=fresh_log)
    finally:  # an interrupt must not save a model that never updates
        model.gradient_steps = gradient_steps


def train(config: TrainConfig, resume: Path | None = None, final_eval: bool = True) -> Path:
    """Run (or resume) one training run. Returns the run directory."""
    if resume is not None:
        run_dir = Path(resume)
        saved = load_config(run_dir)
        if not saved:
            raise FileNotFoundError(f"{run_dir} has no config.json to resume from")
        # A resumed run keeps its original settings; only the total step count can grow.
        config = TrainConfig(
            algo=saved["algo"],
            seed=saved["seed"],
            steps=config.steps,
            env=env_kwargs_from_config(saved),
            n_envs=saved.get("n_envs"),
            run_name=run_dir.name,
            hparams=saved.get("hparams", {}),
            eval_every=saved.get("eval_every", config.eval_every),
            eval_episodes=saved.get("eval_episodes", config.eval_episodes),
            init_from=saved.get("init_from"),
            save_replay_buffer=config.save_replay_buffer,
            vec_env=config.vec_env or saved.get("vec_env"),
            torch_threads=config.torch_threads or saved.get("torch_threads"),
        )
    else:
        name = config.run_name or f"{time.strftime('%Y%m%d-%H%M')}_{config.algo}_s{config.seed}"
        run_dir = RUNS_DIR / name
        if (run_dir / "config.json").exists():
            raise FileExistsError(
                f"{run_dir} already holds a run. Pick another --run-name, or continue it with "
                f"--resume {run_dir}"
            )
    algo = ALGOS[config.algo]
    n_envs = config.n_envs or (8 if config.algo == "ppo" else 1)
    config.n_envs, config.run_name = n_envs, run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    if config.torch_threads:
        torch.set_num_threads(config.torch_threads)
    env = make_env(config, n_envs)

    buffer_path = run_dir / "replay_buffer.pkl"
    needs_refill = False
    if resume is not None:
        model = algo.load(resolve_model(run_dir), env=env, device="cpu")
        saved_checkpoints = checkpoints(run_dir)
        if saved_checkpoints and saved_checkpoints[-1][0] > model.num_timesteps:
            # model.zip is older than the newest checkpoint: the last resume was killed.
            model = algo.load(saved_checkpoints[-1][1], env=env, device="cpu")
        if config.algo == "sac":
            if buffer_path.exists():
                model.load_replay_buffer(buffer_path)
            else:
                needs_refill = True
    elif config.init_from:
        source_path = resolve_model(config.init_from)
        source = algo.load(source_path, device="cpu")
        print(f"starting from {source_path} ({source.num_timesteps} steps)", flush=True)
        if source_path.name != "model.zip":
            print("  note: that is not a run's final model.zip", flush=True)
        if source.observation_space.shape == env.observation_space.shape:
            model = algo.load(
                source_path, env=env, device="cpu", seed=config.seed, **config.hparams
            )
        else:  # the env gained observations (e.g. heading_hold): widen the first layers
            model = algo("MlpPolicy", env, seed=config.seed, device="cpu", **config.hparams)
            grow_observation(source, model)
            print(
                f"grew the observation {source.observation_space.shape[0]} -> "
                f"{env.observation_space.shape[0]} (new inputs start with zero weight)",
                flush=True,
            )
        model.num_timesteps = 0
        if config.algo == "sac":
            model.learning_starts = 0  # no random-action warm-up: the policy already walks
            needs_refill = True
    else:
        model = algo("MlpPolicy", env, seed=config.seed, device="cpu", **config.hparams)
    model.tensorboard_log = str(run_dir)
    done_before = model.num_timesteps
    remaining = config.steps - done_before
    if remaining <= 0:
        env.close()
        raise ValueError(f"{run_dir} is already at {done_before} steps; pass a larger --steps")

    saved_config = {
        **asdict(config),
        "git_commit": git_commit(),
        "versions": versions(),
        "resumed_from_steps": done_before if resume is not None else None,
    }
    (run_dir / "config.json").write_text(json.dumps(saved_config, indent=2))

    callbacks = [
        RewardTermsCallback(),
        CheckpointCallback(max(CHECKPOINT_EVERY // n_envs, 1), str(run_dir / "checkpoints")),
    ]
    if config.eval_every > 0:
        callbacks.append(
            PeriodicEvalCallback(run_dir, config.env, config.eval_every, config.eval_episodes)
        )
    print(f"run: {run_dir}  algo: {config.algo}  env: {config.env}", flush=True)
    if resume is not None:
        print(f"resuming at {done_before} steps, training to {config.steps}", flush=True)

    def stop(signum, frame):  # `kill <pid>` on a background run saves the model like Ctrl-C
        raise KeyboardInterrupt

    previous_handler = signal.signal(signal.SIGTERM, stop)
    start = time.time()
    interrupted = False
    try:
        if needs_refill:
            refill = min(REFILL_STEPS, remaining)
            print(f"replay buffer is empty: collecting {refill} steps before updating", flush=True)
            collect_without_training(model, refill, callbacks, fresh_log=resume is None)
            remaining -= refill
        if remaining > 0:
            model.learn(
                remaining,
                callback=callbacks,
                tb_log_name="tb",
                reset_num_timesteps=resume is None and not needs_refill,
            )
    except KeyboardInterrupt:
        interrupted = True
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    if getattr(model, "_logger", None) is not None:  # unset if stopped before the first step
        model.logger.dump(model.num_timesteps)  # flush what was recorded after the last dump
    minutes = (time.time() - start) / 60
    trained = model.num_timesteps - done_before
    model.save(run_dir / "model")
    if config.save_replay_buffer and config.algo == "sac":
        model.save_replay_buffer(buffer_path)
    env.close()
    print(
        f"trained {trained} steps in {minutes:.1f} min ({trained / max(minutes * 60, 1e-9):.0f}/s)"
    )
    if interrupted:
        print(
            f"interrupted at {model.num_timesteps} steps; model saved. Continue with:\n"
            f"  python3 scripts/train.py --resume {run_dir} --steps {config.steps}"
        )
        return run_dir

    if final_eval:
        run_final_eval(run_dir, config.env)
    return run_dir


def run_final_eval(run_dir: Path, env_kwargs: dict) -> dict:
    """Baselines and the final model on the same seeds, plus the model on held-out seeds."""
    results = {}
    for name in (*BASELINES, str(run_dir)):
        key = name if name in BASELINES else "policy"
        results[key] = evaluate(name, FINAL_EVAL_EPISODES, FINAL_EVAL_SEED, env_kwargs)
        print(format_result(results[key], f"eval {key:7s}"), flush=True)
    results["heldout"] = evaluate(str(run_dir), HELDOUT_EPISODES, HELDOUT_SEED, env_kwargs)
    print(format_result(results["heldout"], "eval heldout"), flush=True)
    (run_dir / "eval.json").write_text(json.dumps(results, indent=2))
    return results
