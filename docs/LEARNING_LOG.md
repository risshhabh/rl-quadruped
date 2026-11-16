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

## Stage 5 — Robust, speed-conditioned, heading-holding walker + tooling (2026-11-15)

**Built**
- Env options, all off by default (`quadruped/env.py`): speed-command ranges with mid-episode
  re-draws and scripted schedules, heading hold (47th observation + reward term), physics
  randomization, and rendering. A recorded rollout (`tests/data/golden_rollout.npz`) proves the
  default env is still bit-for-bit the one Stages 3-4 trained in.
- Training (`quadruped/training.py`): periodic deterministic eval with `best_model.zip`,
  `--resume`, `--init-from` (fine-tune, even into a wider observation), `--hp`, held-out seeds
  in the final eval, model saved on Ctrl-C or `kill`.
- Eval and analysis: body-frame speed, tracking error, heading error, and gait stats; rollout
  plots, GIFs without a window, sweeps (`scripts/sweep.py`), training plots
  (`scripts/plot_run.py`), a runs table (`scripts/list_runs.py`), an HTML report
  (`scripts/report.py`).
- Simulator: styled scene and HUD (`quadruped/viewer.py`), `scripts/play.py` to drive a policy
  with the arrow keys and shove it with the space bar.

**Results (each run = one change, fine-tuned from the run before it)**

| Stage | Change | Result |
|-------|--------|--------|
| 5a | pushes on in training (from scratch, 300k) | 10/10 under 1.1 m/s pushes at 0.48 m/s (Stage 4 walker: 1/10) |
| 5b | speed command 0-0.8 m/s, re-drawn every 3-8 s (200k) | worst speed error 0.07 m/s, 10/10 at every speed |
| 5d | heading hold (200k) | 8 deg mean heading error under pushes, world-x speed = forward speed |
| 5c | friction, payload, motor strength randomized (150k: failed 17/20; resumed to 300k) | 19/20 held-out with everything on (5d model: 18/20) |
| 5p | PPO instead of SAC on the Stage 4 task (3M) | same result as SAC with 10x the steps |

**Concepts**
- *Measure the gait, not just the reward.* The Stage 4 walker scored 0.998 on the velocity term
  while never putting its rear-left foot down: it walked on three legs. Nothing in the reward
  asks for four. Per-foot ground time (`leg_duty`) and the gait diagram exposed it in one plot.
  It also explained the drift (an asymmetric gait turns) and the fragility (2/10 falls at
  0.4 m/s pushes).
- *Robustness is trained, and it reshapes the behavior.* With pushes on from the start (5a), the
  policy uses all four legs: three legs can't absorb a shove. Survival under 1.1 m/s pushes went
  from 1/10 to 10/10 at almost no cost in speed (0.50 -> 0.48 m/s).
- *Conditioning: one input turns one skill into a family.* `v_cmd` was always in the observation,
  but it never changed, so the network learned to ignore it. Drawing a new command per episode
  (and mid-episode) forces the policy to read it. The reward compares speed to the command, so
  no reward change was needed.
- *When a command changes matters.* The command switches after a step's reward and before the
  next observation. Otherwise the policy would be scored against a target it hadn't seen yet.
- *Unobservable = uncontrollable.* Until 5d the policy had no way to know which way it faced, so
  a push turned it for good (up to 100 deg off course mid-training). No reward on heading can fix
  that without an observation of it. One number (heading error) plus a reward on it was enough.
- *Curriculum / fine-tuning.* 5b, 5d and 5c each start from the previous model
  (`--init-from`) and train 150-200k steps instead of 300k+ from scratch. SAC's replay buffer
  starts empty, so the first 10k steps only collect data; updating from a handful of
  transitions would wreck the critic.
- *Growing the observation without forgetting.* A 46-input network can't load into a 47-input
  env. `grow_observation` copies the weights and gives the new input a column of zeros, so the
  policy starts out acting exactly as before and learns to use the new input from there. The
  eval still dipped (3/5 at 100k) while the critics caught up with the new reward term.
- *Sample efficiency vs wall-clock.* PPO used 10x the env steps of SAC for the same walker
  (and 40x to first reach 0.45 m/s without falling: 2.0M vs 50k),
  but each PPO step is ~10x cheaper (no gradient update per step), so both took about 40 minutes.
  SAC wins when simulation is the expensive part; here the simulator runs at 3,300 steps/s and
  SAC spends 95% of its time in gradient updates.
- *Eval noise.* 5-episode periodic evals of the same run swung between 2/5 and 5/5. Stage
  decisions use the final 10 episodes plus 20 held-out ones, and `best_model.zip` is picked on
  those noisy evals, so re-evaluate it before quoting it.

**What broke**
- Stage 5c missed its exit check by one episode at 150k steps (17/20, needed 18). Continued
  the same run to 300k with `--resume` and it passed (19/20). With 20 episodes, one fall is 5
  points: this pass and that fail are inside each other's noise, so the claim is only "no
  worse than before randomization". It also walks slower at 0.5 m/s (0.43 vs 0.50).
- Two runs launched together crawled at 45 steps/s instead of 140: the laptop was on battery in
  low power mode and three jobs shared four fast cores. Aborted and relaunched with
  `--torch-threads`; logged as ABORTED rows. Plugging in doubled the speed.
- PyBullet's software-renderer shadows are anchored at the world origin and smear into streaks
  once the robot walks away. Replaced by a soft shadow projected under the trunk and feet.
- GIFs lost the HUD's colors (orange dots turned brown): a 64-color palette taken from one
  frame. Now the palette comes from frames across the clip.
- Changing the trunk mass with `changeDynamics` silently recomputes its inertia from the
  collision box. Physics randomization passes the inertia explicitly so nominal values restore
  exactly.
- The review caught that motor-strength randomization multiplied torque after the effort clip,
  letting a "strong" motor exceed the URDF limit. Moved inside the clip.
- `SubprocVecEnv` can't start from a script piped on stdin (macOS spawns workers by re-importing
  the main file). Only affects ad-hoc tests; `train.py` has the `__main__` guard.

**Check questions**
1. *The Stage 4 walker's velocity reward was 0.998. Why wasn't that enough to call it a good
   walker?* The reward only measures body-frame speed. It says nothing about which legs are
   used, where the robot ends up, or whether it survives a push. Each of those needed its own
   measurement (leg duty, world-x speed, a push sweep).
2. *Why does `v_cmd` being in the observation not make a policy speed-conditioned?* If the input
   never varies in training, any weight on it works equally well, so the network learns nothing
   about it. At a new value its behavior is whatever those arbitrary weights produce.
3. *Why zero weights for the new observation input instead of small random ones?* Zeros make the
   grown network compute exactly the old function, so walking isn't disturbed on step one.
   Random weights would inject noise proportional to the heading error into every action.
4. *The heading reward is linear in the error, not a Gaussian like the velocity term. Why?* A
   narrow Gaussian is flat far from the target: at 90 deg off, exp(-(1.57^2)/0.25) is 0.00005,
   so there is no slope to follow. A linear term has the same slope from any heading.
5. *PPO and SAC took the same wall-clock time. When would you still prefer SAC?* When each env
   step is expensive (a slow simulator, or a real robot): SAC's deterministic policy walked at
   0.45 m/s after 50k steps; PPO's first did so, without falling, at 2.0M.
