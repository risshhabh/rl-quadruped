"""Interactive session behind scripts/play.py: a policy, its env, and the keys that steer it."""

import math
import time

import numpy as np
import pybullet as p

from quadruped.env import POLICY_DT, A1Env
from quadruped.evaluation import BASELINES, load_policy
from quadruped.runs import find_run_dir, resolve_model

SPEED_STEP, TURN_STEP = 0.1, math.radians(15)
RESET_AFTER_FALL_S = 1.5
KEY_HINTS = "arrows: speed / turn   space: push   r: reset   c: camera   p: pause"


class Session:
    """One interactive run: a policy, an env it controls, and the targets the keys change."""

    def __init__(self, policy: str, env_kwargs: dict, seed: int, kick: float, headless: bool):
        v_cmd = env_kwargs.get("v_cmd", 0.5)
        # A speed-conditioned model may be driven anywhere in its training range.
        self.v_range = tuple(v_cmd) if np.ndim(v_cmd) else (0.0, 1.0)
        start = float(np.clip(0.5, *self.v_range)) if np.ndim(v_cmd) else float(v_cmd)
        self.env = A1Env(
            v_cmd=start,
            reset_noise=env_kwargs.get("reset_noise", 0.0),
            heading_hold=env_kwargs.get("heading_hold", False),
            render_mode=None if headless else "human",
        )
        self.policy = load_policy(policy, self.env, seed)
        self.seed, self.kick = seed, kick
        self.can_steer = self.env.heading_hold
        self.paused = self.slow = False
        self.falls = 0
        self.fell_at: float | None = None
        run_dir = None if policy in BASELINES else find_run_dir(resolve_model(policy))
        self.env.hud.title = run_dir.name if run_dir else f"{policy} action"
        self.env.hud.notes = [KEY_HINTS]
        self.obs, _ = self.env.reset(seed=seed)
        self.heading = 0.0

    def reset(self) -> None:
        self.seed += 1
        v_cmd = self.env.v_cmd
        self.obs, _ = self.env.reset(seed=self.seed)
        self.heading = 0.0
        self.env.set_command(v_cmd=v_cmd)
        self.obs = self.env.observe()
        self.fell_at = None
        if self.env.live_hud is not None:
            self.env.live_hud.reset()

    def handle_keys(self, events: dict[int, int]) -> None:
        """Apply the keys pressed since the last step (PyBullet key code -> state flags)."""
        pressed = {key for key, state in events.items() if state & p.KEY_WAS_TRIGGERED}
        v_cmd = self.env.v_cmd
        if p.B3G_UP_ARROW in pressed:
            v_cmd += SPEED_STEP
        if p.B3G_DOWN_ARROW in pressed:
            v_cmd -= SPEED_STEP
        v_cmd = round(float(np.clip(v_cmd, *self.v_range)), 2)
        if self.can_steer:
            if p.B3G_LEFT_ARROW in pressed:
                self.heading += TURN_STEP
            if p.B3G_RIGHT_ARROW in pressed:
                self.heading -= TURN_STEP
        self.env.set_command(v_cmd=v_cmd, heading=self.heading if self.can_steer else None)
        self.obs = self.env.observe()
        if ord(" ") in pressed:  # shove from the robot's left or right
            side = self.env.np_random.choice([-1.0, 1.0]) * math.pi / 2
            self.env.push(self.kick, self.env.robot.yaw() + side)
        if ord("r") in pressed:
            self.reset()
        if ord("p") in pressed:
            self.paused = not self.paused
        if ord("s") in pressed:
            self.slow = not self.slow
        hud = self.env.live_hud
        if hud is not None:
            if ord("c") in pressed:
                hud.free_camera = False
                hud.camera.cycle()
            if ord("f") in pressed:
                hud.free_camera = not hud.free_camera

    def step(self) -> None:
        if self.paused:
            return
        if self.fell_at is not None:  # lie there for a moment, then start over
            if time.time() - self.fell_at > RESET_AFTER_FALL_S:
                self.reset()
            return
        self.obs, _, terminated, truncated, _ = self.env.step(self.policy(self.obs))
        if terminated:
            self.falls += 1
            self.fell_at = time.time()
        elif truncated:
            self.reset()
        status = f"falls: {self.falls}" + ("" if self.can_steer else "   (this policy can't steer)")
        self.env.hud.notes = [KEY_HINTS + "   " + status]

    def run(self, duration: float | None, headless: bool) -> None:
        frames = 0
        while duration is None or frames < round(duration / POLICY_DT):
            start = time.time()
            if not headless:
                if not self.env.bc.isConnected():  # window closed
                    break
                self.handle_keys(self.env.bc.getKeyboardEvents())
            self.step()
            frames += 1
            if not headless:  # real time (or quarter speed)
                frame = POLICY_DT * (4 if self.slow else 1)
                time.sleep(max(0.0, frame - (time.time() - start)))
