"""Command-line layer: env flags -> A1Env kwargs, and each script end to end on tiny inputs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from quadruped.cli import add_env_args, env_kwargs_from_args, parse_schedule

SCRIPTS = Path(__file__).parent.parent / "scripts"
TRAINED_ENV = {"v_cmd": [0.0, 0.8], "cmd_interval_s": [3.0, 8.0], "push_speed": 1.1}


def env_kwargs(argv, base=None, **defaults):
    parser = argparse.ArgumentParser()
    add_env_args(parser, **defaults)
    return env_kwargs_from_args(parser, parser.parse_args(argv), base)


def test_flags_not_given_keep_the_base_env():
    assert env_kwargs([], TRAINED_ENV) == TRAINED_ENV


def test_training_defaults_and_ranges():
    defaults = {"v_cmd": [0.0], "reset_noise": 0.1, "push_speed": 1.1}
    assert env_kwargs([], **defaults) == {"v_cmd": 0.0, "reset_noise": 0.1, "push_speed": 1.1}
    ranged = env_kwargs(["--v-cmd", "0", "0.8", "--cmd-interval", "3", "8"], **defaults)
    assert ranged["v_cmd"] == [0.0, 0.8] and ranged["cmd_interval_s"] == [3.0, 8.0]
    assert env_kwargs(["--randomize-physics"], **defaults)["randomize_physics"] is True


def test_fixed_command_override_drops_the_redraw_interval():
    """Evaluating a speed-conditioned model at one speed must not keep its training interval."""
    kwargs = env_kwargs(["--v-cmd", "0.5", "--push-speed", "0"], TRAINED_ENV)
    assert kwargs == {"v_cmd": 0.5, "push_speed": 0.0}


def test_physics_randomization_can_be_switched_off():
    base = {**TRAINED_ENV, "randomize_physics": True}
    assert "randomize_physics" not in env_kwargs(["--no-randomize-physics"], base)
    assert env_kwargs([], base)["randomize_physics"] is True


def test_bad_env_flags_exit_with_a_message():
    with pytest.raises(SystemExit):
        env_kwargs(["--v-cmd", "0", "0.4", "0.8"])
    with pytest.raises(SystemExit):
        env_kwargs(["--v-cmd", "0.5", "--cmd-interval", "3", "8"])


def test_parse_schedule():
    assert parse_schedule("0:0,4:0.5,10:0.8") == [(0.0, 0.0), (4.0, 0.5), (10.0, 0.8)]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_schedule("0=0.5")


def run_script(name, *args, cwd):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def test_evaluate_script_writes_results_plot_and_gif(tmp_path):
    done = run_script(
        "evaluate.py",
        *("--policy", "zero", "--episodes", "1", "--push-speed", "0"),
        *("--schedule", "0:0,1:0.4", "--out", "res.json"),
        *("--plot", "rollout.png", "--record", "clip.gif", "--record-seconds", "1"),
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert "survived 1/1" in done.stdout
    assert json.loads((tmp_path / "res.json").read_text())["mean_v_cmd"] == pytest.approx(0.38)
    assert (tmp_path / "rollout.png").exists() and (tmp_path / "clip.gif").exists()


def test_scripts_report_a_missing_model_without_a_traceback(tmp_path):
    for script, args in (
        ("evaluate.py", ["--policy", "runs/nope"]),
        ("sweep.py", ["--policy", "runs/nope", "--param", "v_cmd", "--values", "0"]),
        ("train.py", ["--resume", "runs/nope"]),
        ("plot_run.py", ["runs/nope"]),
    ):
        done = run_script(script, *args, cwd=tmp_path)
        assert done.returncode == 1, script
        assert "error:" in done.stderr and "Traceback" not in done.stderr, script


def test_sweep_and_list_runs_scripts(tmp_path):
    done = run_script(
        "sweep.py",
        *("--policy", "zero", "--param", "v_cmd", "--values", "0", "0.5"),
        *("--episodes", "1", "--push-speed", "0", "--plot", "sweep.png", "--out", "sweep.json"),
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "sweep.png").exists()
    assert len(json.loads((tmp_path / "sweep.json").read_text())["zero action"]) == 2

    (tmp_path / "runs" / "a").mkdir(parents=True)
    (tmp_path / "runs" / "a" / "config.json").write_text(json.dumps({"algo": "sac", "v_cmd": 0.5}))
    listed = run_script("list_runs.py", cwd=tmp_path)
    assert listed.returncode == 0 and "v_cmd 0.5" in listed.stdout


def test_report_script_builds_a_page(tmp_path):
    run_dir = tmp_path / "runs" / "a"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"algo": "sac", "v_cmd": 0.5, "steps": 10}))
    done = run_script("report.py", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    page = (tmp_path / "runs" / "report.html").read_text()
    assert "0.5 m/s · no pushes" in page and "No finished runs yet" in page
