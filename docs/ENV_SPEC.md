# Env spec

Status: design target. Values marked (verify) get confirmed in Stage 2.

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
