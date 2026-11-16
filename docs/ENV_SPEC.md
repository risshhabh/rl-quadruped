# Env spec

Status: implemented in `quadruped/env.py` and `quadruped/robot.py`. Everything from "Commands"
down to "Rendering" was added in Stage 5 and is off by default: with a fixed `v_cmd` and no
physics randomization the env is bit-for-bit the one the Stage 3-4 models were trained in
(`tests/test_env.py::test_golden_rollout_unchanged`).

## Robot
- URDF `a1/a1.urdf` (pybullet_data). 12 revolute motors, named `{FR,FL,RR,RL}_{hip,upper,lower}_joint`.
- Motor order everywhere (obs, action): FR, FL, RR, RL; within a leg: hip, upper, lower.
- Look motors up by name at load time; never hard-code indices.
- Standing pose (verified Stage 2): hip 0, upper 0.9, lower -1.8 rad. Spawn height 0.269 m
  (computed from toe positions); settles at 0.262 m under PD, max joint sag 0.051 rad.
- Effort limits from URDF: hip 20 Nm, upper/lower 55 Nm.

## Timing
- Physics 500 Hz (dt = 0.002 s). Policy 50 Hz: each action held for 10 physics steps.
- Episode: 1000 policy steps = 20 s sim time.

## Action (Box(-1, 1, (12,)))
- target_q = standing_pose + 0.3 * action
- torque = clip(kp*(target_q - q) - kd*qdot, -limit, limit), recomputed every physics step
- kp = 100, kd = 2 (verified Stage 2: holds pose 10 s, tilt < 0.6 deg). Default velocity motors disabled at reset.

## Observation (body frame, each scaled to ~[-1,1])
| Part | Size |
|------|------|
| gravity direction in body frame | 3 |
| base linear velocity | 3 |
| base angular velocity | 3 |
| joint angles - standing pose | 12 |
| joint velocities | 12 |
| previous action | 12 |
| speed command v_cmd | 1 |
Total: 46. Scales: lin vel x1, ang vel x0.25, joint pos x2, joint vel x0.1, then clip +-5.
Checked under random actions + pushes: joint vel p99 = 13 rad/s -> 1.3; 0% of values clipped.

## Reward (per policy step)
Weights: velocity 1.0, straight 0.25, tilt 0.5, height 10, bounce 0.5, torque 2e-5,
action_rate 0.01 (`quadruped/env.py`; was 0.05 in Stage 3, lowered because random actions
went net negative at v_cmd=0.5: -0.25/step -> +0.064). Standing at v_cmd=0 earns ~1.25/step;
at v_cmd=0.5 standing earns 0.62/step and walking up to ~1.2.
- + exp(-(vx - v_cmd)^2 / 0.25)  (main term, in [0,1])
- + small term for staying straight (low yaw rate / lateral drift)
- - small penalties: tilt, height error, vertical bounce (vz^2), torque^2, action change^2
- Must stay net positive per step. Every term goes in `info["reward_terms"]`.

## Perturbations (Stage 3)
- Reset noise on joint angles and random horizontal pushes on the base.
- Magnitudes tuned so the zero-action policy falls in >= 5/10 eval episodes:
  push 1.1 m/s added to base velocity, random horizontal direction, every 1-3 s; joint noise
  +-0.1 rad at reset. Zero action: 10/10 survive at 1.0 m/s, 1/10 at 1.1 (sharp cliff).
- Eval always reports random-action and zero-action baselines next to the policy.

## Episode end
- terminated: base height < 0.15 m, OR tilt > 60 deg, OR trunk touches ground
- truncated: 1000 steps reached (and not terminated)

## Commands (Stage 5b)
- `v_cmd=0.5`: one fixed speed command (Stages 3-4).
- `v_cmd=(low, high)`: a new command is drawn uniformly at every reset.
- `cmd_interval_s=(low, high)`: with a range, the command is also re-drawn every few seconds
  inside the episode, so the policy practices speeding up and slowing down.
- `reset(options={"v_cmd_schedule": [(time_s, v_cmd), ...]})`: scripted command for one episode
  (eval and demos).
- The command changes after a step's reward is computed and before the next observation is
  built. So the command in the observation is always the one the next reward is measured
  against, and `info["v_cmd"]` is the one the current reward used.

## Physics randomization (Stage 5c)
`randomize_physics=True` re-draws three things the policy cannot observe at every reset:

| What | Range | Nominal |
|------|-------|---------|
| ground friction, as a multiple of nominal | 0.6 to 1.4 | plane 1.0 x toe 0.5 |
| payload added to the trunk | -0.5 to +2.0 kg | trunk 4.7 kg, robot 12.5 kg |
| motor strength, drawn per motor | 0.85 to 1.15 | 1.0 |

- Trunk inertia is scaled with its mass. Motor strength multiplies the PD torque before the
  effort-limit clip, so a strong motor still never exceeds the URDF limit.
- The draw is returned in `reset()`'s info as `info["physics"]`.
- Random draws at reset happen in a fixed order (joint noise, first push time, command,
  physics, start heading), so turning a feature on never changes the seeds of the ones before it.

## Heading hold (Stage 5d; changes DECISIONS.md, approved 2026-11-15)
`heading_hold=True` lets the robot hold a course and be steered. Off by default.

- Observation grows to 47: the last entry is the heading error in rad,
  `wrap(heading_cmd - yaw)` in (-pi, pi]. Positive means the target is to the left.
- Reward gains `heading = 0.5 * (1 - |error| / pi)`: 0.5 when facing the target, 0 when facing
  away. Standing at v_cmd=0.5 then earns about 1.1/step and walking on course about 1.75.
- Target heading is 0 (world +x). At reset the robot is turned by a random +-1.0 rad, so every
  episode starts with a correction to make; pushes add more.
- `reset(options={"heading_schedule": [(time_s, heading_rad), ...]})` scripts the target.
- A 46-D model can be fine-tuned into this env: `train.py --init-from <run> --heading-hold`
  widens the first layers with zero weights, so the policy starts out unchanged.

## Info (every step)
| Key | Meaning |
|-----|---------|
| `reward_terms` | every reward term, signed |
| `base_pos` | base position in the world frame (m) |
| `yaw` | heading in rad, 0 = world +x |
| `v_cmd` | the command this step's reward used |
| `forward_speed` | body-frame vx (m/s): the quantity `v_cmd` asks for |
| `foot_contacts` | 4 bools, FR FL RR RL: toe on the ground |
| `pushed` | whether a push was applied at the start of this step |
| `heading_cmd` | target heading (rad) this step's heading reward used |

## Eval metrics (`quadruped/evaluation.py`)
- `mean_forward_speed`: body-frame vx averaged over the episode. This is what the speed command
  controls, and what the Stage 5 exit checks use.
- `mean_speed`: progress along world x divided by time (the Stage 4 metric). It drops when the
  robot turns, which the policy can neither see nor correct (heading is not observed).
- `speed_rmse`: RMS of `forward_speed - v_cmd` over an episode's steps, averaged over episodes.
  Pushes alone put a floor of about 0.15 m/s under it.
- `mean_abs_y_drift`, `mean_abs_yaw_deg`: sideways distance and heading at episode end.
- `mean_heading_error_deg`: angle between heading and its target, averaged over the episode.
- `leg_duty`: fraction of the time each foot is on the ground. `stride_hz`: touchdowns per foot
  per second. A leg near 0 is being carried, not used.

## Rendering
- `render_mode="human"`: PyBullet window with a styled scene, a smooth follow camera, and a live
  overlay (speed and target, command arrow, path trail, feet that light up on contact).
- `render_mode="rgb_array"`: `render()` returns a 640x400 RGB frame with the same scene and a
  drawn HUD, using PyBullet's software renderer (no window; ~130 ms per frame). Used for GIFs.
- Styling lives in `quadruped/viewer.py` and is visual only: it never touches the physics, and
  with `render_mode=None` (training) none of it runs.
