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

## Stage 3 — Env at v_cmd=0, train + evaluate (2026-11-15)

**Built:** `quadruped/env.py` (A1Env), `quadruped/evaluation.py` + `scripts/evaluate.py`
(zero / random / model), `scripts/train.py` (SAC/PPO, reward terms in TensorBoard, baselines in
eval.json), `tests/test_env.py` (check_env, terminated vs truncated, reward-term sums, seeded pushes).

**Result:** SAC 100k steps (19 min CPU) under 1.1 m/s pushes: return 1136, survived 9/10.
Zero action 555 (1/10), random 87 (0/10). Held-out 20 episodes: 19/20.

**Concepts**
- *The env contract:* SB3 only sees `reset -> (obs, info)` and
  `step -> (obs, r, terminated, truncated, info)`. Silent failures live in that contract
  (scaling, frames, flags, signs), so it gets tests and a reviewer before any training.
- *Baselines decide whether a test means anything:* zero action = "PD holds the pose", which
  stands forever. Pushes were tuned until it falls (sharp cliff: 10/10 survive at 1.0 m/s,
  1/10 at 1.1). Only then does "survives 9/10" show that SAC learned something.
- *Reading training curves:* episode length 216 -> 764 and the action_rate penalty
  -0.44 -> -0.03 show the policy first stops thrashing, then learns to absorb pushes.
  The entropy coefficient falling 0.8 -> 0.014 is SAC automatically turning down exploration.
- *Policies find strategies you didn't write:* the height penalty is 4x zero action's. The
  policy crouches ~3 cm (lower center of mass = harder to tip), trading a tiny penalty
  for survival.

**What broke**
- `from scripts.evaluate import ...` failed (`scripts/` isn't a package). Eval logic moved to
  `quadruped/evaluation.py`; the script is a thin CLI.
- Debug sliders, then a weak test assertion (`next_push > 50` was true even with no push);
  replaced with "the robot moved > 4 cm" after measuring 9 cm pushed vs 1 cm unpushed.
- `rl-reviewer` wasn't available until a Claude Code restart (agents load at session start);
  ran the same checklist via a general-purpose agent instead.
- The reviewer's joint-velocity clipping worry was checked by measurement (0% clipped), not
  by changing the code on a guess.

**Check questions**
1. *Why does the policy's eval return have std 37 while zero action's is 369?*
   Zero action either survives (~1200) or falls early (~150): a bimodal outcome. The policy
   almost always survives, so its returns cluster near 1100-1200.
2. *Training used the same push strength as eval. What could go wrong if training pushes were
   much weaker than eval's?* The policy would never see states where it is about to tip, so it
   has no learned recovery there (distribution shift), and eval survival would drop.
3. *ep_rew_mean in TensorBoard was ~660 at 77k, but eval gave 1136. Why the gap?* Training
   uses the stochastic policy (exploration noise) and averages the last 100 episodes,
   including older, worse ones. Eval uses the deterministic mean action from the final model.

## Stage 4 — Walk forward at v_cmd=0.5 (2026-11-15)

**Built:** no new modules. Stage 4 config (v_cmd 0.5, pushes off), action_rate weight
0.05 -> 0.01, and eval output for sideways drift and final yaw.

**Result:** SAC 300k steps (36 min CPU): 0.496 m/s forward, 10/10 survived, return 1228.
Zero action 614 at 0 m/s; random 31, falls 9/10. Held-out 20 episodes: 0.493 m/s, 20/20.

**Concepts**
- *Net-positive reward is a constraint you re-check whenever the task changes.* At v_cmd=0 random
  actions earned +0.3/step; at v_cmd=0.5 the velocity term shrank and they went to -0.25/step.
  A policy that's losing reward every step learns to end episodes early, i.e. to fall. Measuring
  the random baseline per term caught it before any training.
- *Local optima:* standing still at v_cmd=0.5 earns 0.62/step with no fall risk. The velocity
  term has a slope at vx=0 (exp with sigma^2 = 0.25), so small forward creep pays, and SAC
  climbed out within ~20k steps (velocity term 0.22 -> 0.86).
- *The reward is not the metric:* at 100k the velocity term was 0.994 (body-frame vx ~ 0.5) but
  world-x speed was only 0.339 m/s. The robot walked in an arc (7 m sideways, 78 deg) because it
  can't observe its heading and the straight term only penalizes yaw *rate*. By 300k this
  shrank to 14 deg on its own, but it's still not corrected by design.
- *Distribution shift, measured:* trained without pushes, the walker survives only 1/10 under
  1.1 m/s pushes. Robustness only comes from what training showed it.

**What broke**
- Random-action reward went net negative (fixed via the action_rate weight; logged in ENV_SPEC).
- `train.py` defaults to 1.1 m/s pushes; Stage 4 had to pass `--push-speed 0`. Caught by
  `rl-reviewer`, verified in the run's config.json.
- The first launch was from a session that was later restarted; the training process survived
  and the harness reported exit -1. Always check outputs on disk, not only the exit code.

**Check questions**
1. *Why check speed in the world frame at eval when the reward uses body-frame vx?* The reward is
   what the policy optimizes; the metric is what we actually want. Using a different measurement
   for eval exposes ways of earning reward without doing the task (here: walking in an arc).
2. *Why didn't the robot fix its heading itself?* Heading isn't in the observation, so the policy
   can't tell it has turned. It can only keep yaw rate near zero, and a small bias of
   ~0.07 rad/s costs almost nothing in the straight term.
3. *Training stopped at the right time here. What would you watch to stop a run early?*
   reward_terms/velocity stuck near 0.37 (standing), ep_len_mean falling (lunging and falling),
   ent_coef collapsing while velocity is flat (exploration died).
