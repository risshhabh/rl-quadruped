"""Gymnasium env: A1 tracks a forward speed command v_cmd. Contract: docs/ENV_SPEC.md."""

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from pybullet_utils.bullet_client import BulletClient

from quadruped.robot import A1, PHYSICS_HZ, STANDING_POSE, SUBSTEPS

EPISODE_STEPS = 1000
POLICY_DT = SUBSTEPS / PHYSICS_HZ  # 0.02 s

# Observation scales: multiply raw values so typical magnitudes land in ~[-1, 1].
LIN_VEL_SCALE = 1.0  # m/s
ANG_VEL_SCALE = 0.25  # rad/s
JOINT_POS_SCALE = 2.0  # rad offset from standing pose
JOINT_VEL_SCALE = 0.1  # rad/s
OBS_CLIP = 5.0

# Reward weights (see ENV_SPEC "Reward").
W_VEL = 1.0
W_STRAIGHT = 0.25
W_TILT = 0.5
W_HEIGHT = 10.0
W_BOUNCE = 0.5
W_TORQUE = 2e-5
W_ACTION_RATE = 0.01  # 0.05 made random actions net negative at v_cmd=0.5

MIN_HEIGHT = 0.15
MAX_TILT = np.radians(60)


class A1Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": int(1 / POLICY_DT)}

    def __init__(
        self,
        v_cmd: float = 0.0,
        reset_noise: float = 0.0,
        push_speed: float = 0.0,
        push_interval_s: tuple[float, float] = (1.0, 3.0),
        render_mode: str | None = None,
    ):
        self.v_cmd = v_cmd
        self.reset_noise = reset_noise
        self.push_speed = push_speed
        self.push_interval_s = push_interval_s
        self.render_mode = render_mode
        mode = p.GUI if render_mode == "human" else p.DIRECT
        self.bc = BulletClient(connection_mode=mode)
        self.robot = A1(self.bc)
        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, (46,), np.float32)
        self.prev_action = np.zeros(12)
        self.steps = 0
        self.next_push = 0

    def _schedule_push(self) -> None:
        lo, hi = self.push_interval_s
        self.next_push = self.steps + round(self.np_random.uniform(lo, hi) / POLICY_DT)

    def _push(self) -> None:
        """Kick the base: add a random horizontal velocity of magnitude push_speed."""
        angle = self.np_random.uniform(0, 2 * np.pi)
        lin, ang = self.bc.getBaseVelocity(self.robot.id)
        kick = self.push_speed * np.array([np.cos(angle), np.sin(angle), 0.0])
        self.bc.resetBaseVelocity(self.robot.id, np.array(lin) + kick, ang)

    def _obs(self) -> np.ndarray:
        lin_vel, ang_vel = self.robot.base_velocity_body()
        obs = np.concatenate(
            [
                self.robot.gravity_body(),
                lin_vel * LIN_VEL_SCALE,
                ang_vel * ANG_VEL_SCALE,
                (self.robot.joint_angles() - STANDING_POSE) * JOINT_POS_SCALE,
                self.robot.joint_velocities() * JOINT_VEL_SCALE,
                self.prev_action,
                [self.v_cmd],
            ]
        )
        return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.robot.reset(joint_noise=self.reset_noise, rng=self.np_random)
        self.prev_action = np.zeros(12)
        self.steps = 0
        self._schedule_push()
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.push_speed > 0 and self.steps == self.next_push:
            self._push()
            self._schedule_push()
        torque_sq = self.robot.step(action)
        self.steps += 1

        lin_vel, ang_vel = self.robot.base_velocity_body()
        gravity = self.robot.gravity_body()
        height = self.robot.base_position()[2]
        vz_world = self.bc.getBaseVelocity(self.robot.id)[0][2]
        terms = {
            "velocity": W_VEL * np.exp(-((lin_vel[0] - self.v_cmd) ** 2) / 0.25),
            "straight": W_STRAIGHT * np.exp(-(lin_vel[1] ** 2 + ang_vel[2] ** 2) / 0.25),
            "tilt": -W_TILT * (gravity[0] ** 2 + gravity[1] ** 2),
            "height": -W_HEIGHT * (height - self.robot.standing_height) ** 2,
            "bounce": -W_BOUNCE * vz_world**2,
            "torque": -W_TORQUE * torque_sq.sum(),
            "action_rate": -W_ACTION_RATE * np.sum((action - self.prev_action) ** 2),
        }
        terms = {k: float(v) for k, v in terms.items()}
        reward = sum(terms.values())
        self.prev_action = action

        terminated = bool(
            height < MIN_HEIGHT or self.robot.tilt() > MAX_TILT or self.robot.trunk_touches_ground()
        )
        truncated = bool(self.steps >= EPISODE_STEPS and not terminated)
        info = {"reward_terms": terms, "base_pos": self.robot.base_position().copy()}
        return self._obs(), float(reward), terminated, truncated, info

    def close(self) -> None:
        if self.bc is not None:
            self.bc.disconnect()
            self.bc = None
