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
        assert clip.n_frames == 75 and clip.size == (640, 400)  # every 2nd step = 25 fps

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


def test_play_session_keys_change_targets_and_push():
    import pybullet as p

    from quadruped.play import SPEED_STEP, TURN_STEP, Session

    down = p.KEY_WAS_TRIGGERED
    session = Session("zero", {"v_cmd": [0.0, 0.8], "heading_hold": True}, 0, 1.1, headless=True)
    assert session.env.v_cmd == 0.5 and session.can_steer
    session.handle_keys({p.B3G_UP_ARROW: down, p.B3G_LEFT_ARROW: down})
    assert session.env.v_cmd == pytest.approx(0.5 + SPEED_STEP)
    assert session.env.heading_cmd == pytest.approx(TURN_STEP)
    assert session.obs[-2] == pytest.approx(0.6)  # the policy sees the new target at once
    for _ in range(5):
        session.handle_keys({p.B3G_UP_ARROW: down})
    assert session.env.v_cmd == 0.8  # clamped to the range the model was trained on

    session.handle_keys({ord(" "): down})
    session.step()
    sideways = session.env.robot.base_velocity_body()[0][1]
    assert abs(sideways) > 0.3  # the shove comes from the side

    session.handle_keys({ord("p"): down})
    steps = session.env.steps
    session.step()
    assert session.paused and session.env.steps == steps
    session.handle_keys({ord("p"): down, ord("r"): down})
    assert session.env.steps == 0 and session.env.v_cmd == 0.8  # reset keeps the speed target
    session.env.close()


def test_play_session_without_heading_hold_cannot_steer():
    import pybullet as p

    from quadruped.play import Session

    session = Session("zero", {"v_cmd": 0.5}, 0, 1.1, headless=True)
    session.handle_keys({p.B3G_LEFT_ARROW: p.KEY_WAS_TRIGGERED})
    assert not session.can_steer and session.env.heading_cmd == 0.0
    assert session.obs.shape == (46,)
    session.run(duration=0.2, headless=True)
    assert session.env.steps == 10
    session.env.close()


def test_hud_drawing_and_camera_modes():
    from quadruped.viewer import CAMERAS, HudState, Renderer, draw_hud, style_scene

    env = A1Env(**STILL)
    env.reset(seed=0)
    style_scene(env.robot)
    renderer = Renderer(env.robot, width=320, height=200)
    plain = renderer.frame()
    assert plain.shape == (200, 320, 3)
    hud = HudState(speed=0.4, v_cmd=0.5, heading_cmd=0.3, pushed_ago_s=0.1, notes=["a note"])
    drawn = draw_hud(plain, hud)
    assert drawn.shape == plain.shape and (drawn != plain).any()
    assert (drawn[100:, 160:] == plain[100:, 160:]).all()  # the HUD stays in the top corners
    seen = {renderer.camera.cycle() for _ in CAMERAS}
    assert seen == set(CAMERAS)
    env.close()
