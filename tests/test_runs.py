"""Run-directory helpers: model lookup, configs from old and new runs, checkpoints."""

import json

import pytest

from quadruped import runs


def make_run(tmp_path, config, files=("model.zip",)):
    run_dir = tmp_path / "20261115-0000_sac_test_s0"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config))
    for name in files:
        (run_dir / name).write_bytes(b"")
    return run_dir


def test_legacy_config_gives_env_kwargs(tmp_path):
    legacy = {"algo": "sac", "seed": 0, "v_cmd": 0.5, "reset_noise": 0.1, "push_speed": 0.0}
    run_dir = make_run(tmp_path, legacy)
    assert runs.env_kwargs_from_config(runs.load_config(run_dir)) == {
        "v_cmd": 0.5,
        "reset_noise": 0.1,
        "push_speed": 0.0,
    }


def test_new_config_env_block_wins(tmp_path):
    config = {"algo": "ppo", "v_cmd": 0.0, "env": {"v_cmd": [0.0, 0.8], "push_speed": 1.1}}
    run_dir = make_run(tmp_path, config)
    assert runs.env_kwargs_from_config(runs.load_config(run_dir))["v_cmd"] == [0.0, 0.8]


def test_config_found_from_checkpoint_path(tmp_path):
    """Checkpoints sit one directory below config.json; PPO checkpoints must not load as SAC."""
    run_dir = make_run(tmp_path, {"algo": "ppo"})
    checkpoint = run_dir / "checkpoints" / "rl_model_50000_steps.zip"
    checkpoint.write_bytes(b"")
    assert runs.load_config(checkpoint)["algo"] == "ppo"
    assert runs.load_config(run_dir / "model.zip")["algo"] == "ppo"
    assert runs.load_config(tmp_path / "elsewhere.zip") == {}


def test_checkpoints_sorted_by_steps(tmp_path):
    run_dir = make_run(tmp_path, {"algo": "sac"})
    for steps in (100000, 50000, 250000):
        (run_dir / "checkpoints" / f"rl_model_{steps}_steps.zip").write_bytes(b"")
    (run_dir / "checkpoints" / "notes.txt").write_text("ignored")
    assert [steps for steps, _ in runs.checkpoints(run_dir)] == [50000, 100000, 250000]


def test_resolve_model(tmp_path):
    run_dir = make_run(tmp_path, {"algo": "sac"})
    assert runs.resolve_model(run_dir) == run_dir / "model.zip"
    assert runs.resolve_model(run_dir / "model") == run_dir / "model.zip"  # .zip is optional

    unfinished = make_run(tmp_path / "other", {"algo": "sac"}, files=())
    with pytest.raises(FileNotFoundError):
        runs.resolve_model(unfinished)
    newest = unfinished / "checkpoints" / "rl_model_100000_steps.zip"
    newest.write_bytes(b"")
    (unfinished / "checkpoints" / "rl_model_50000_steps.zip").write_bytes(b"")
    assert runs.resolve_model(unfinished) == newest  # falls back to the newest checkpoint

    with pytest.raises(FileNotFoundError):
        runs.resolve_model(tmp_path / "missing.zip")


def test_summarize_run(tmp_path):
    run_dir = make_run(tmp_path, {"algo": "sac", "seed": 3, "steps": 1000, "v_cmd": 0.5})
    assert runs.summarize_run(run_dir)["status"] == "no eval"
    (run_dir / "eval.json").write_text(json.dumps({"policy": {"mean_return": 12.0}}))
    row = runs.summarize_run(run_dir)
    assert row["status"] == "done" and row["policy"]["mean_return"] == 12.0
    assert row["env"] == {"v_cmd": 0.5}
    assert runs.summarize_run(tmp_path) is None  # not a run directory
    assert [r["run"] for r in runs.list_runs(tmp_path)] == [run_dir.name]
