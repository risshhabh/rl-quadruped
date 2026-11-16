"""Evaluation: episode metrics, summaries, traces, GIFs, and the plots built from them."""

import numpy as np
import pytest

from quadruped import plotting
from quadruped.env import A1Env
from quadruped.evaluation import (
    evaluate,
    format_result,
    load_policy,
    run_episode,
    sweep,
    trace_episode,
)

STILL = {"v_cmd": 0.0, "reset_noise": 0.1, "push_speed": 0.0}


@pytest.fixture
def env():
    e = A1Env(**STILL)
    yield e
    e.close()


def test_zero_policy_episode_metrics(env):
    episode = run_episode(env, load_policy("zero", env, 0), seed=0, max_steps=100, keep_trace=True)
    assert episode["length"] == 100 and not episode["fell"]
    assert abs(episode["forward_speed"]) < 0.02 and abs(episode["world_speed"]) < 0.02
    assert episode["speed_rmse"] < 0.05  # standing still tracks v_cmd = 0
    assert episode["duty_factor"] > 0.95 and min(episode["leg_duty"]) > 0.9
    assert episode["return"] == pytest.approx(sum(episode["term_sums"].values()))
    trace = episode["trace"]
    assert trace["t"][-1] == pytest.approx(2.0)
    assert trace["foot_contacts"].shape == (100, 4)
    assert all(len(trace[k]) == 100 for k in ("forward_speed", "v_cmd", "height", "x", "y"))


def test_random_policy_falls_and_is_counted(env):
    episode = run_episode(env, load_policy("random", env, 3), seed=3)
    assert episode["fell"] and episode["length"] < 1000


def test_evaluate_summary_is_seeded_and_json_ready():
    import json

    a = evaluate("random", 2, 10_000, STILL)
    b = evaluate("random", 2, 10_000, STILL)
    assert a == b
    assert a["episodes"] == 2 and a["survived"] + a["falls"] == 2
    assert [e["seed"] for e in a["per_episode"]] == [10_000, 10_001]
    assert set(a["leg_duty"]) == {"FR", "FL", "RR", "RL"}
    assert a["reward_terms_per_step"].keys() == {
        "velocity",
        "straight",
        "tilt",
        "height",
        "bounce",
        "torque",
        "action_rate",
    }
    json.dumps(a)  # plain Python types only
    assert "survived" in format_result(a)


def test_evaluate_accepts_a_function_and_a_schedule():
    res = evaluate(
        lambda obs: np.zeros(12),
        1,
        0,
        STILL,
        v_cmd_schedule=[(0.0, 0.2), (10.0, 0.6)],
        policy_name="hold",
    )
    assert res["policy"] == "hold"
    assert res["mean_v_cmd"] == pytest.approx(0.4)  # 10 s at 0.2, 10 s at 0.6
    assert res["speed_rmse"] > 0.2  # standing still does not track the command


def test_sweep_changes_one_setting():
    results = sweep("zero", "v_cmd", [0.0, 0.5], 1, 0, STILL)
    assert [r["env"]["v_cmd"] for r in results] == [0.0, 0.5]
    assert results[0]["mean_return"] > results[1]["mean_return"]  # standing matches v_cmd = 0


def test_trace_gif_and_plots(tmp_path):
    from PIL import Image

    gif = tmp_path / "clip.gif"
    episode = trace_episode("zero", 0, {**STILL, "push_speed": 1.1}, gif=gif, seconds=3.0)
    assert episode["length"] == 150 and episode["trace"]["pushed"].sum() >= 1
    with Image.open(gif) as clip:
        assert clip.n_frames == 75 and clip.size == (480, 320)  # every 2nd step = 25 fps

    assert plotting.plot_rollout(episode["trace"], tmp_path / "rollout.png", "test").stat().st_size
    results = {"zero action": sweep("zero", "v_cmd", [0.0, 0.5], 1, 0, STILL)}
    assert plotting.plot_sweep("v_cmd", [0.0, 0.5], results, tmp_path / "sweep.png").exists()


def test_contact_spans():
    t = np.arange(1, 7) * 0.02
    contact = np.array([True, True, False, False, True, False])
    spans = plotting._contact_spans(contact, t, 0.02)
    assert spans == [pytest.approx((0.0, 0.04)), pytest.approx((0.08, 0.02))]


def test_smooth_is_a_trailing_mean():
    assert plotting._smooth(np.array([2.0, 4.0, 6.0, 8.0]), 2).tolist() == [2.0, 3.0, 5.0, 7.0]
