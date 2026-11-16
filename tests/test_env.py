"""Env contract tests (Stage 3), plus commands, physics randomization, and rendering (Stage 5)."""

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from quadruped.env import EPISODE_STEPS, HEADING_RESET_RANGE, PAYLOAD_RANGE, A1Env


@pytest.fixture
def env():
    e = A1Env()
    yield e
    e.close()


def test_check_env(env):
    check_env(env, warn=True)


def test_obs_in_space_and_seeded(env):
    a, b = A1Env(reset_noise=0.1), A1Env(reset_noise=0.1)
    assert np.array_equal(a.reset(seed=3)[0], b.reset(seed=3)[0])
    a.close()
    b.close()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_reward_terms_sum_and_net_positive_standing(env):
    env.reset(seed=0)
    for _ in range(50):
        _, reward, _, _, info = env.step(np.zeros(12))
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
    assert reward > 0.9  # standing still at v_cmd=0 is close to the max (1.25)


def test_zero_action_truncates_not_terminates(env):
    env.reset(seed=0)
    for _ in range(EPISODE_STEPS - 1):
        _, _, terminated, truncated, _ = env.step(np.zeros(12))
        assert not terminated and not truncated
    _, _, terminated, truncated, _ = env.step(np.zeros(12))
    assert truncated and not terminated  # exactly at step 1000


def test_fall_terminates(env):
    env.reset(seed=0)
    # Flip the robot onto its back: tilt > 60 deg and trunk on the ground.
    env.bc.resetBasePositionAndOrientation(env.robot.id, [0, 0, 0.2], [1, 0, 0, 0])
    _, _, terminated, truncated, _ = env.step(np.zeros(12))
    assert terminated and not truncated


def test_pushes_are_seeded():
    a, b = A1Env(push_speed=1.1), A1Env(push_speed=1.1)
    a.reset(seed=7)
    b.reset(seed=7)
    for _ in range(200):  # first push lands at step 50-150
        obs_a = a.step(np.zeros(12))[0]
        obs_b = b.step(np.zeros(12))[0]
    assert np.array_equal(obs_a, obs_b)
    assert np.linalg.norm(a.robot.base_position()[:2]) > 0.04  # pushed: ~0.09 m, unpushed: ~0.01 m
    a.close()
    b.close()


def test_golden_rollout_unchanged():
    """Fixed-command dynamics must stay bit-for-bit what the Stage 3-4 models were trained on.

    tests/data/golden_rollout.npz was recorded at commit 26c0f39 (v_cmd 0.5, reset noise 0.1,
    pushes 1.1 m/s, seed 123). If this fails, old runs no longer reproduce.
    """
    golden = np.load(Path(__file__).parent / "data" / "golden_rollout.npz")
    env = A1Env(v_cmd=0.5, reset_noise=0.1, push_speed=1.1)
    obs, _ = env.reset(seed=123)
    assert np.array_equal(obs, golden["obs"][0])
    for i, action in enumerate(golden["actions"]):
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.array_equal(obs, golden["obs"][i + 1]), f"obs differs at step {i}"
        assert reward == golden["rewards"][i], f"reward differs at step {i}"
    assert np.array_equal(info["base_pos"], golden["final_base_pos"])
    env.close()


def test_obs_finite_under_random_actions_and_pushes():
    env = A1Env(v_cmd=(0.0, 0.8), reset_noise=0.1, push_speed=1.1, randomize_physics=True)
    obs, _ = env.reset(seed=1)
    env.action_space.seed(1)
    for _ in range(300):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()


def test_info_reports_speed_contacts_and_command(env):
    env.reset(seed=0)
    for _ in range(25):
        _, _, _, _, info = env.step(np.zeros(12))
    assert info["foot_contacts"].all()  # standing: all four feet down
    assert abs(info["forward_speed"]) < 0.05
    assert info["v_cmd"] == 0.0 and info["pushed"] is False
    assert abs(info["yaw"]) < 0.05


def test_command_range_is_sampled_per_episode_and_seeded():
    a, b = A1Env(v_cmd=(0.2, 0.8)), A1Env(v_cmd=(0.2, 0.8))
    obs_a, info_a = a.reset(seed=5)
    obs_b, info_b = b.reset(seed=5)
    assert info_a["v_cmd"] == info_b["v_cmd"] and np.array_equal(obs_a, obs_b)
    assert obs_a[-1] == pytest.approx(info_a["v_cmd"])  # the policy sees the command
    commands = {a.reset()[1]["v_cmd"] for _ in range(5)}
    assert len(commands) == 5 and all(0.2 <= c <= 0.8 for c in commands)
    a.close()
    b.close()


def test_command_redrawn_mid_episode_before_the_obs():
    env = A1Env(v_cmd=(0.0, 0.8), cmd_interval_s=(0.2, 0.4))
    obs, info = env.reset(seed=2)
    seen = [info["v_cmd"]]
    for _ in range(60):  # 1.2 s: at least 3 re-draws
        rewarded_against = obs[-1]
        obs, _, _, _, info = env.step(np.zeros(12))
        # The reward for a step uses the command the policy saw when it chose the action.
        assert info["v_cmd"] == pytest.approx(rewarded_against)
        if obs[-1] != pytest.approx(seen[-1]):
            seen.append(float(obs[-1]))
    assert len(seen) >= 4
    env.close()


def test_command_schedule_overrides_the_command(env):
    obs, info = env.reset(seed=0, options={"v_cmd_schedule": [(0.0, 0.3), (0.1, 0.6)]})
    assert info["v_cmd"] == 0.3 and obs[-1] == pytest.approx(0.3)
    for _ in range(5):  # 0.1 s
        obs, _, _, _, info = env.step(np.zeros(12))
    assert info["v_cmd"] == 0.3 and obs[-1] == pytest.approx(0.6)
    obs, info = env.reset(seed=0)  # the schedule lasts one episode
    assert info["v_cmd"] == 0.0


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        A1Env(v_cmd=(0.8, 0.0))
    with pytest.raises(ValueError):
        A1Env(v_cmd=0.5, cmd_interval_s=(2.0, 4.0))
    with pytest.raises(ValueError):
        A1Env(render_mode="video")


def test_physics_randomization_changes_and_restores_the_robot():
    env = A1Env(randomize_physics=True)
    nominal_mass = env.robot.trunk_mass
    draws = []
    for seed in (0, 1):
        _, info = env.reset(seed=seed)
        physics = info["physics"]
        lo, hi = PAYLOAD_RANGE
        assert lo <= physics["payload"] <= hi
        mass = env.bc.getDynamicsInfo(env.robot.id, -1)[0]
        assert mass == pytest.approx(nominal_mass + physics["payload"])
        friction = env.bc.getDynamicsInfo(env.robot.plane, -1)[1]
        assert friction == pytest.approx(physics["friction_scale"])
        assert np.array_equal(env.robot.motor_strength, physics["motor_strength"])
        draws.append(physics["payload"])
    assert draws[0] != draws[1]

    env.robot.set_physics()  # defaults = nominal robot, exactly
    trunk = env.bc.getDynamicsInfo(env.robot.id, -1)
    assert trunk[0] == nominal_mass and trunk[2] == env.robot.trunk_inertia
    assert env.bc.getDynamicsInfo(env.robot.plane, -1)[1] == env.robot.ground_friction
    env.close()


def test_weak_motors_produce_less_torque():
    env = A1Env()
    env.reset(seed=0)
    full = env.robot.step(np.ones(12))
    env.reset(seed=0)
    env.robot.set_physics(motor_strength=0.5)
    half = env.robot.step(np.ones(12))
    assert np.all(half <= full) and np.any(half < full)
    assert np.all(np.sqrt(full) <= env.robot.torque_limit + 1e-6)
    env.reset(seed=0)
    env.robot.set_physics(motor_strength=1.5)  # a strong motor still respects the URDF limit
    assert np.all(np.sqrt(env.robot.step(np.ones(12))) <= env.robot.torque_limit + 1e-6)
    env.close()


def test_rgb_array_render_follows_the_robot():
    env = A1Env(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (320, 480, 3) and frame.dtype == np.uint8
    assert frame.std() > 10  # an actual picture, not a blank frame
    env.close()


def test_heading_hold_adds_an_observation_and_a_reward_term():
    env = A1Env(heading_hold=True)
    assert env.observation_space.shape == (47,)
    obs, _ = env.reset(seed=0)
    start_yaw = env.robot.yaw()
    assert 0.05 < abs(start_yaw) <= HEADING_RESET_RANGE  # starts turned away from the target
    assert obs[-1] == pytest.approx(-start_yaw, abs=1e-6)  # error = target (0) - yaw
    _, reward, _, _, info = env.step(np.zeros(12))
    expected = 0.5 * (1 - abs(env.heading_error()) / np.pi)
    assert info["reward_terms"]["heading"] == pytest.approx(expected, abs=1e-3)
    assert reward == pytest.approx(sum(info["reward_terms"].values()))
    check_env(env, warn=True)
    env.close()


def test_heading_error_wraps_and_follows_a_schedule():
    env = A1Env(heading_hold=True)
    obs, _ = env.reset(seed=0, options={"heading_schedule": [(0.0, 3.0), (0.04, -3.0)]})
    env.robot.set_base_yaw(-3.0)
    # From -3.0 to +3.0 the short way round is 0.28 rad to the right, not 6 rad to the left.
    assert env.heading_error() == pytest.approx(-(2 * np.pi - 6.0))
    for _ in range(2):
        obs, _, _, _, info = env.step(np.zeros(12))
    assert info["heading_cmd"] == 3.0 and env.heading_cmd == -3.0  # switched after 0.04 s
    assert obs[-1] == pytest.approx(env.heading_error(), abs=1e-6)
    env.close()


def test_without_heading_hold_nothing_changes(env):
    obs, _ = env.reset(seed=0)
    assert obs.shape == (46,) and env.robot.yaw() == 0.0
    _, _, _, _, info = env.step(np.zeros(12))
    assert "heading" not in info["reward_terms"]
