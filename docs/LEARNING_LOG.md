# Learning log

One section per stage: what was built, key concepts, what broke, and check questions with answers.

## Stage 0 — Setup (2026-11-15)

**Built:** Claude Code config (CLAUDE.md, docs/, `/train` + `/teach` skills, read-only
`rl-reviewer` subagent, ruff + bash-guard hooks) and `scripts/check_setup.py`.

**Concepts**
- *Context engineering:* Claude starts every session cold. CLAUDE.md and docs are advice it
  reads; hooks are rules the harness enforces no matter what the model does.
- *Joint names vs indices:* the A1 URDF has 21 joints but only 12 motors (indices 1,3,4,6,...).
  Fixed joints sit between them, so `range(12)` would drive the wrong joints. Look up by name.

**What broke**
- `OMP: Error #15` on `import numpy; import torch`: conda-forge numpy and pip torch each
  loaded their own OpenMP runtime. Fix: torch from conda-forge, sharing one libomp. The
  `KMP_DUPLICATE_LIB_OK` env var would hide it but can silently give wrong results.
- The bash guard blocked our own commit because the message text said "rm runs/". Fix: only
  match `rm` at command position. Lesson: test hooks against harmless commands too.

**Check question:** If the robot falls at step 400 vs hits the 1000-step limit, which is
`terminated` and which is `truncated`, and why does mixing them up hurt SAC?
*Answer:* fall → terminated (no future reward); time limit → truncated (future reward still
exists). If a timeout were `terminated`, the critic's target drops the bootstrap term, so good
states get valued at ~1 step of reward instead of ~1/(1-gamma) steps. Since the obs has no clock,
the same state gets contradictory targets. The reverse mistake (fall as truncated) makes falling
look nearly free.

## Stage 1 — SAC on Pendulum-v1 (2026-11-15)

**Built:** `scripts/sac_pendulum.py`. 20k steps, ~3 min CPU. Eval -118 (seed 0), -144 (seed 1);
random -1230. Exit check > -250 passed.

**Concepts**
- *Off-policy + replay buffer:* SAC stores `(s, a, r, s', terminated)` and trains on random
  old batches, so each sample is reused many times. Sample efficiency matters when every step
  costs 10 physics steps.
- *Always compare to a baseline:* -118 means nothing without the random policy's -1230.

**What broke:** SB3 warned the eval env wasn't wrapped in `Monitor`; fixed so reported returns
are the true episode returns.

**Check question:** Why can SAC's critic learn from transitions collected by an old policy, but
PPO can't?
*Answer:* the critic target uses only `r, s'` from the buffer and samples `a'` from the
*current* policy, so who picked the old action doesn't matter (Q is defined for any action).
The actor update also samples fresh actions for old states. PPO's advantages come from
multi-step returns of the old policy; the ratio pi_new/pi_old goes far out of the clip range,
so old data gives zero or unstable gradients.

## Stage 2 — Robot wrapper (2026-11-15)

**Built:** `quadruped/robot.py` (A1 class), `tests/test_robot.py` (exit check),
`scripts/inspect_robot.py` (GUI sliders). The repo is installed editable so `import quadruped` works.

**Concepts**
- *PD control = virtual spring + damper:* `torque = kp*(target-q) - kd*qdot`. The policy picks
  where the springs pull, not the torques. PyBullet's default velocity motors must be disabled
  (force 0) or they fight our torques.
- *Steady-state sag:* a spring only pushes when stretched, so joints sag until
  `kp * error = load torque`: 0.051 rad * 100 ≈ 5 N·m.
- *Spawn height:* computed from toe positions in the standing pose (0.269 m). Stage 0 spawned
  at 0.32 m with straight legs, so the robot started inside the ground.

**Result:** 10 s of zero action: height 0.260–0.267 m, tilt < 0.6 deg, no trunk contact.

**What broke:** debug sliders don't exist in DIRECT mode (`Failed to read parameter`); the
headless smoke-test path now skips them.

**Check question:** Halve kp to 50 with kd = 2. What happens to the sag, the response, and why
must PD run at 500 Hz instead of 50 Hz?
*Answer:* sag roughly doubles (~0.1 rad, a bit more since a bent knee carries more load).
The response is slower and softer, with relatively more damping (`zeta ∝ kd/sqrt(kp)`) so less
overshoot, but worse tracking under load. At 50 Hz the torque is held fixed for 20 ms while the
light leg passes its target, causing overshoot or oscillation. The control loop must be much
faster than the dynamics it controls.
