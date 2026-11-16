"""Gymnasium env: A1 tracks a forward speed command v_cmd. Contract: docs/ENV_SPEC.md."""

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from pybullet_utils.bullet_client import BulletClient

from quadruped import viewer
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
W_HEADING = 0.5  # only with heading_hold

# Heading hold: the robot starts each episode turned by up to this much from its target heading.
HEADING_RESET_RANGE = 1.0  # rad

MIN_HEIGHT = 0.15
MAX_TILT = np.radians(60)

# Physics randomization ranges, re-drawn every episode (see ENV_SPEC "Physics randomization").
FRICTION_SCALE_RANGE = (0.6, 1.4)  # x nominal ground friction
PAYLOAD_RANGE = (-0.5, 2.0)  # kg added to the 4.7 kg trunk
MOTOR_STRENGTH_RANGE = (0.85, 1.15)  # x torque, drawn per motor


class A1Env(gym.Env):
    """v_cmd is one speed, or a (low, high) range to draw a new command from every episode.

    With a range, cmd_interval_s=(low, high) also re-draws the command every few seconds
    inside an episode, so the policy sees speed changes. For a scripted episode pass
    reset(options={"v_cmd_schedule": [(time_s, v_cmd), ...]}).

    heading_hold=True adds the heading error (target heading - yaw) as a 47th observation and
    a reward for facing the target, so the robot can hold its course and be steered:
    reset(options={"heading_schedule": [(time_s, heading_rad), ...]}).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": int(1 / POLICY_DT)}

    def __init__(
        self,
        v_cmd: float | Sequence[float] = 0.0,
        reset_noise: float = 0.0,
        push_speed: float = 0.0,
        push_interval_s: tuple[float, float] = (1.0, 3.0),
        cmd_interval_s: Sequence[float] | None = None,
        randomize_physics: bool = False,
        heading_hold: bool = False,
        render_mode: str | None = None,
    ):
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")
        if np.ndim(v_cmd) == 0:
            self.v_cmd_range = None
            self.default_v_cmd = float(v_cmd)
        else:
            low, high = (float(v) for v in v_cmd)
            if low > high:
                raise ValueError(f"v_cmd range must be (low, high), got {v_cmd}")
            self.v_cmd_range = (low, high)
            self.default_v_cmd = low
        self.v_cmd = self.default_v_cmd
        if cmd_interval_s is not None and self.v_cmd_range is None:
            raise ValueError("cmd_interval_s needs a v_cmd range to draw from")
        self.cmd_interval_s = None if cmd_interval_s is None else tuple(cmd_interval_s)
        self.reset_noise = reset_noise
        self.push_speed = push_speed
        self.push_interval_s = push_interval_s
        self.randomize_physics = randomize_physics
        self.heading_hold = heading_hold
        self.heading_cmd = 0.0  # target heading, rad about world z
        self.render_mode = render_mode
        if render_mode == "human":
            self.bc = BulletClient(connection_mode=p.GUI, options=viewer.WINDOW_OPTIONS)
        else:
            self.bc = BulletClient(connection_mode=p.DIRECT)
        self.robot = A1(self.bc)
        # Rendering is visual only: the styled scene steps exactly like the plain one.
        self.renderer = self.live_hud = None
        self.hud = viewer.HudState()
        self.last_push_step = -1000
        if render_mode is not None:
            viewer.style_scene(self.robot)
        if render_mode == "rgb_array":
            self.renderer = viewer.Renderer(self.robot)
        elif render_mode == "human":
            viewer.setup_window(self.bc)
            self.live_hud = viewer.LiveHud(self.robot)
        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)
        obs_size = 47 if heading_hold else 46
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, (obs_size,), np.float32)
        self.prev_action = np.zeros(12)
        self.steps = 0
        self.next_push = -1  # set by reset()
        self.next_cmd = -1
        self.cmd_schedule: list[tuple[int, float]] | None = None
        self.heading_schedule: list[tuple[int, float]] = []
        self.physics: dict = {}

    def _schedule_push(self) -> None:
        lo, hi = self.push_interval_s
        self.next_push = self.steps + max(1, round(self.np_random.uniform(lo, hi) / POLICY_DT))

    def _push(self) -> None:
        """Kick the base: add a random horizontal velocity of magnitude push_speed."""
        self.push(self.push_speed, self.np_random.uniform(0, 2 * np.pi))

    def push(self, speed: float, angle: float) -> None:
        """Add `speed` m/s to the base velocity, along world direction `angle` (rad)."""
        lin, ang = self.bc.getBaseVelocity(self.robot.id)
        kick = speed * np.array([np.cos(angle), np.sin(angle), 0.0])
        self.bc.resetBaseVelocity(self.robot.id, np.array(lin) + kick, ang)
        self.last_push_step = self.steps

    def set_command(self, v_cmd: float | None = None, heading: float | None = None) -> None:
        """Change the speed and/or heading target from outside (the interactive viewer).

        Call observe() afterwards so the policy sees the new target before it acts.
        """
        if v_cmd is not None:
            self.v_cmd = self.default_v_cmd = float(v_cmd)
        if heading is not None:
            self.heading_cmd = float(heading)

    def observe(self) -> np.ndarray:
        """The current observation, e.g. after set_command()."""
        return self._obs()

    def _update_command(self) -> None:
        """Change v_cmd if it's time. Runs before the observation is built, so the policy
        always sees the command its next step is rewarded against."""
        if self.cmd_schedule is not None:
            while self.cmd_schedule and self.cmd_schedule[0][0] <= self.steps:
                self.v_cmd = self.cmd_schedule.pop(0)[1]
        elif self.v_cmd_range is not None and self.steps == self.next_cmd:
            self.v_cmd = float(self.np_random.uniform(*self.v_cmd_range))
            if self.cmd_interval_s is not None:
                lo, hi = self.cmd_interval_s
                interval = self.np_random.uniform(lo, hi)
                self.next_cmd = self.steps + max(1, round(interval / POLICY_DT))

    def heading_error(self) -> float:
        """Target heading minus yaw, wrapped to (-pi, pi]. Positive: the target is to the left."""
        error = self.heading_cmd - self.robot.yaw()
        return float(np.arctan2(np.sin(error), np.cos(error)))

    def _update_heading(self) -> None:
        """Apply a scripted heading target, like _update_command before the observation."""
        while self.heading_schedule and self.heading_schedule[0][0] <= self.steps:
            self.heading_cmd = self.heading_schedule.pop(0)[1]

    def _draw_physics(self) -> None:
        self.physics = {
            "friction_scale": float(self.np_random.uniform(*FRICTION_SCALE_RANGE)),
            "payload": float(self.np_random.uniform(*PAYLOAD_RANGE)),
            "motor_strength": self.np_random.uniform(*MOTOR_STRENGTH_RANGE, 12),
        }
        self.robot.set_physics(**self.physics)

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
                [self.heading_error()] if self.heading_hold else [],
            ]
        )
        return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.robot.reset(joint_noise=self.reset_noise, rng=self.np_random)
        self.prev_action = np.zeros(12)
        self.steps = 0
        self.last_push_step = -1000
        self._schedule_push()
        # New random draws go after the ones above, so fixed-command runs keep their seeds.
        schedule = (options or {}).get("v_cmd_schedule")
        self.cmd_schedule = (
            None if not schedule else sorted((round(t / POLICY_DT), float(v)) for t, v in schedule)
        )
        self.v_cmd = self.default_v_cmd
        self.next_cmd = 0
        self._update_command()
        if self.randomize_physics:
            self._draw_physics()
        self.heading_cmd = 0.0
        self.heading_schedule = sorted(
            (round(t / POLICY_DT), float(h)) for t, h in (options or {}).get("heading_schedule", [])
        )
        if self.heading_hold:
            # Start turned away from the target, so the policy practices turning back to it.
            self.robot.set_base_yaw(
                self.np_random.uniform(-HEADING_RESET_RANGE, HEADING_RESET_RANGE)
            )
            self._update_heading()
        if self.render_mode is not None:
            self._update_view(0.0, self.robot.foot_contacts())
        return self._obs(), {"v_cmd": self.v_cmd, "physics": self.physics}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        pushed = self.push_speed > 0 and self.steps == self.next_push
        if pushed:
            self._push()
            self._schedule_push()
        pushed = pushed or self.last_push_step == self.steps  # a push() call from outside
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
        if self.heading_hold:
            # Linear, so there is a slope toward the target from any heading.
            terms["heading"] = W_HEADING * (1 - abs(self.heading_error()) / np.pi)
        terms = {k: float(v) for k, v in terms.items()}
        reward = sum(terms.values())
        self.prev_action = action

        terminated = bool(
            height < MIN_HEIGHT or self.robot.tilt() > MAX_TILT or self.robot.trunk_touches_ground()
        )
        truncated = bool(self.steps >= EPISODE_STEPS and not terminated)
        info = {
            "reward_terms": terms,
            "base_pos": self.robot.base_position().copy(),
            "yaw": self.robot.yaw(),
            "v_cmd": self.v_cmd,  # the command this step was rewarded against
            "forward_speed": float(lin_vel[0]),  # body frame, what v_cmd asks for
            "foot_contacts": self.robot.foot_contacts(),
            "pushed": bool(pushed),
            "heading_cmd": self.heading_cmd,
        }
        if self.render_mode is not None:
            self._update_view(info["forward_speed"], info["foot_contacts"])
        self._update_command()
        self._update_heading()
        return self._obs(), float(reward), terminated, truncated, info

    def _update_view(self, forward_speed: float, foot_contacts) -> None:
        """Refresh what the HUD shows; in the window, also move the camera and the overlays."""
        self.hud.time_s = self.steps * POLICY_DT
        self.hud.speed = forward_speed
        self.hud.v_cmd = self.v_cmd
        self.hud.yaw = self.robot.yaw()
        self.hud.heading_cmd = self.heading_cmd if self.heading_hold else None
        self.hud.foot_contacts = tuple(bool(c) for c in foot_contacts)
        self.hud.pushed_ago_s = (self.steps - self.last_push_step) * POLICY_DT
        viewer.show_foot_contacts(self.robot, foot_contacts)
        if self.live_hud is not None:
            self.live_hud.update(self.hud, self.steps)

    def render(self):
        if self.render_mode == "rgb_array":
            return self.renderer.frame(self.hud)
        return None  # "human" renders in the PyBullet window as the sim steps

    def close(self) -> None:
        if self.bc is not None:
            self.bc.disconnect()
            self.bc = None
