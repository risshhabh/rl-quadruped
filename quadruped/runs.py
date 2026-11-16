"""Run directories: find models, configs, checkpoints, and TensorBoard scalars under runs/<run_id>/.

Layout written by scripts/train.py:
    config.json         CLI args, env kwargs, hyperparameters, versions
    model.zip           final model          best_model.zip   best periodic-eval return
    checkpoints/        rl_model_<steps>_steps.zip
    eval_history.json   periodic eval during training
    eval.json           final eval: zero / random / policy (+ held-out seeds)
    tb_<n>/             TensorBoard event files
"""

import json
import re
from pathlib import Path

import numpy as np

RUNS_DIR = Path("runs")
# Runs from Stages 3-4 stored the env settings as flat keys in config.json.
LEGACY_ENV_KEYS = ("v_cmd", "reset_noise", "push_speed")
PAUSE_S = 300  # a longer gap between TensorBoard events means the run was paused


def find_run_dir(model_path: Path) -> Path | None:
    """The run directory a model file belongs to (checkpoints live one level down)."""
    for parent in list(Path(model_path).parents)[:2]:
        if (parent / "config.json").exists():
            return parent
    return None


def load_config(path: Path) -> dict:
    """config.json for a run directory or any model file inside it ({} if there is none)."""
    path = Path(path)
    run_dir = path if path.is_dir() else find_run_dir(path)
    if run_dir is None or not (run_dir / "config.json").exists():
        return {}
    return json.loads((run_dir / "config.json").read_text())


def env_kwargs_from_config(config: dict) -> dict:
    """The A1Env kwargs a run was trained with."""
    if "env" in config:
        return dict(config["env"])
    return {k: config[k] for k in LEGACY_ENV_KEYS if k in config}


def checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """(steps, path) for every checkpoint in a run, oldest first."""
    found = []
    for path in (Path(run_dir) / "checkpoints").glob("rl_model_*_steps.zip"):
        match = re.fullmatch(r"rl_model_(\d+)_steps", path.stem)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def resolve_model(path: str | Path) -> Path:
    """Turn a run directory or model path into a model .zip; the error lists known runs."""
    path = Path(path)
    if path.is_dir():
        if (path / "model.zip").exists():
            return path / "model.zip"
        saved = checkpoints(path)
        if saved:  # run still training or interrupted: use its newest checkpoint
            return saved[-1][1]
        raise FileNotFoundError(f"{path} has no model.zip and no checkpoints")
    if path.exists():
        return path
    if path.with_suffix(".zip").exists():
        return path.with_suffix(".zip")
    known = sorted(p.parent.name for p in RUNS_DIR.glob("*/model.zip"))
    hint = f" Runs with a model: {', '.join(known)}" if known else ""
    raise FileNotFoundError(f"no model at {path}.{hint}")


def load_scalars(run_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """All TensorBoard scalars of a run: tag -> {"steps", "values", "minutes"}.

    "minutes" is wall-clock training time since the first event. Gaps longer than PAUSE_S
    (the run was stopped and resumed later) are not counted.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events: dict[str, list] = {}
    for event_dir in sorted(d for d in Path(run_dir).glob("tb_*") if d.is_dir()):
        acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            events.setdefault(tag, []).extend(acc.Scalars(tag))
    if not events:
        return {}
    walls = np.unique([e.wall_time for series in events.values() for e in series])
    gaps = np.diff(walls)
    elapsed = np.concatenate([[0.0], np.cumsum(np.where(gaps > PAUSE_S, 0.0, gaps))])
    scalars = {}
    for tag, series in events.items():
        series = sorted(series, key=lambda e: e.step)
        wall = np.array([e.wall_time for e in series])
        scalars[tag] = {
            "steps": np.array([e.step for e in series]),
            "values": np.array([e.value for e in series]),
            "minutes": elapsed[np.searchsorted(walls, wall)] / 60,
        }
    return scalars


def load_eval_history(run_dir: Path) -> list[dict]:
    """Periodic eval results written during training (or backfilled from checkpoints)."""
    path = Path(run_dir) / "eval_history.json"
    return json.loads(path.read_text()) if path.exists() else []


def summarize_run(run_dir: Path) -> dict | None:
    """One row for the runs table: config plus final eval numbers (None if not an A1 run)."""
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    if not config:
        return None
    row = {
        "run": run_dir.name,
        "algo": config.get("algo", "?"),
        "seed": config.get("seed"),
        "steps": config.get("steps"),
        "env": env_kwargs_from_config(config),
        "status": "no eval",
    }
    eval_path = run_dir / "eval.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text())
        if isinstance(results.get("policy"), dict):  # written by train.py's final eval
            row["status"] = "done"
            row["policy"] = results["policy"]
            row["zero"] = results.get("zero")
            row["heldout"] = results.get("heldout")
    if row["status"] != "done" and checkpoints(run_dir):
        row["status"] = f"stopped at {checkpoints(run_dir)[-1][0] // 1000}k+ steps"
    return row


def list_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    rows = (summarize_run(d) for d in sorted(Path(runs_dir).iterdir()) if d.is_dir())
    return [r for r in rows if r is not None]
