"""Stage 3 env contract tests."""

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from quadruped.env import EPISODE_STEPS, A1Env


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
