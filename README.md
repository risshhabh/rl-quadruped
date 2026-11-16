# rl-quadruped

Teaching a simulated Unitree A1 quadruped to walk with Soft Actor-Critic (SAC), using PyBullet
wrapped in a Gymnasium env and Stable-Baselines3. Everything trains on a laptop CPU.

![The trained policy speeding up, turning 50 degrees, and taking pushes](docs/media/walker.gif)

*One policy: it follows a speed target (0.3, then 0.7, then 0.2 m/s), turns to a new heading at
6 s, and recovers from 1.1 m/s shoves. Recorded with `scripts/evaluate.py --record`.*

**Result.** The final model (`5c` below, 1.0M training steps across four chained runs):

| Check | Result |
|-------|--------|
| Speed tracking, targets 0 / 0.2 / 0.4 / 0.6 / 0.8 m/s, no pushes | 0.00 / 0.17 / 0.35 / 0.54 / 0.72 m/s, 10/10 survived at each |
| 1.1 m/s pushes every 1-3 s at 0.5 m/s | 10/10 survived, 0.43 m/s, 10 deg mean heading error |
| Pushes + random speed targets + randomized friction, payload, motor strength (20 held-out episodes) | 19/20 survived |

For scale: holding the standing pose with the PD controller alone survives 1/10 under those
pushes, and the first walker (Stage 4, trained without pushes) also survives 1/10.

## How it works

- **Robot:** `a1/a1.urdf` from `pybullet_data`, 12 motors mapped by joint name.
- **Control:** policy at 50 Hz, physics at 500 Hz. Actions in [-1, 1] are offsets from the
  standing pose (`target_q = stand + 0.3 * action`) tracked by a PD controller (kp 100, kd 2),
  clipped to the URDF effort limits.
- **Observation (46-D, body frame):** gravity direction, base linear/angular velocity, joint
  angles and velocities, previous action, speed target. With heading hold, a 47th: the angle to
  the target heading.
- **Reward:** `exp(-(vx - v_cmd)^2 / 0.25)` for tracking the speed target, a straightness bonus,
  a heading bonus (with heading hold), and small penalties for tilt, height error, bounce,
  torque, and jerky actions. Always net positive; every term is in `info["reward_terms"]`.
- **Episode end:** `terminated` on a fall (height < 0.15 m, tilt > 60 deg, trunk contact);
  `truncated` at 1000 steps (20 s).

Full contract: [`docs/ENV_SPEC.md`](docs/ENV_SPEC.md). Design choices and why:
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Progress

Each stage changes one thing and has an exit check ([`docs/ROADMAP.md`](docs/ROADMAP.md)); every
run is a row in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

| Stage | Goal | Result |
|-------|------|--------|
| 0 | Setup check | passes |
| 1 | SAC on Pendulum-v1 | -118 / -144 (random ~-1200) |
| 2 | Robot wrapper holds the standing pose 10 s | passes (`tests/test_robot.py`) |
| 3 | Stand under random 1.1 m/s pushes | 9/10 survive, return 1136 vs zero-action 555 |
| 4 | Walk at 0.5 m/s | 0.496 m/s, 0/10 falls (but on three legs, and 1/10 under pushes) |
| 5a | Walk under pushes | 10/10 under 1.1 m/s pushes at 0.48 m/s, on all four legs |
| 5b | One model for any speed, 0 to 0.8 m/s | worst speed error 0.07 m/s, 10/10 at every speed |
| 5d | Heading hold | 8 deg mean heading error under pushes (was up to 100 deg) |
| 5c | Randomized friction, payload, motor strength | 19/20 held-out episodes with everything on |
| 5p | Side study: PPO vs SAC on Stage 4 | same walker, 10x the env steps, similar wall-clock |

Stages 5b, 5d and 5c are fine-tuned from the stage before (`--init-from`), 150-300k steps each.

![Survival and speed against push strength](docs/media/push_sweep.png)

*Training with pushes (5a) is what makes the walker robust; walking speed barely changes.*

![Measured speed against the speed target](docs/media/speed_sweep.png)

*A policy trained at one speed ignores the target (orange). Varying the target in training (5b)
makes it follow.*

![One scripted episode: speed, heading, height, gait, path](docs/media/rollout.png)

*`evaluate.py --plot`: speed and heading against their targets, pushes as orange lines, and
which feet are on the ground.*

What the notes behind these numbers say, in plain language:
[`docs/LEARNING_LOG.md`](docs/LEARNING_LOG.md).

## Setup

PyBullet and PyTorch must come from conda-forge (pip's torch bundles its own libomp, which
crashes with conda numpy via `OMP: Error #15`).

```bash
conda create -n quadruped -c conda-forge python=3.11 pybullet pytorch numpy
conda activate quadruped
pip3 install -r requirements.txt
pip3 install -e . --no-deps
python3 scripts/check_setup.py --seed 0   # prints ALL CHECKS PASSED
```

## Usage

Trained models live in `runs/<run_id>/` (not in git). A model is always evaluated in the env it
was trained in unless you override it with flags.

```bash
# Drive a policy live: arrow keys set speed and heading, space shoves it, c changes camera
python3 scripts/play.py --policy runs/<run_id>

# Train. Outputs: model.zip, best_model.zip, checkpoints, eval_history.json, eval.json, TensorBoard
python3 scripts/train.py --seed 0 --steps 300000 --v-cmd 0.5 --push-speed 1.1 --run-name walk
python3 scripts/train.py --init-from runs/walk --v-cmd 0 0.8 --cmd-interval 3 8 --steps 200000
python3 scripts/train.py --resume runs/walk --steps 500000     # continue a run

# Evaluate: numbers, a plot of one episode, a GIF (no window needed)
python3 scripts/evaluate.py --policy runs/walk
python3 scripts/evaluate.py --policy runs/walk --plot rollout.png --record walk.gif \
    --schedule 0:0.3,4:0.7 --heading-schedule 0:0,6:50
python3 scripts/evaluate.py --policy zero        # baselines: zero (PD only) or random

# Compare policies across push strength or speed target
python3 scripts/sweep.py --policy runs/a runs/b zero --param push_speed --values 0 0.5 1.1

# Look at runs
python3 scripts/list_runs.py                     # table of every run
python3 scripts/plot_run.py runs/walk            # training curves -> runs/walk/training.png
python3 scripts/report.py --gifs                 # runs/report.html: all runs on one page
tensorboard --logdir runs

# Inspect joints with GUI sliders; tests; lint
python3 scripts/inspect_robot.py
python3 -m pytest -q
ruff check . && ruff format --check .
```

Every script has `--help` with examples.

## Layout

```
quadruped/   robot.py (A1 wrapper, PD control)   env.py (Gymnasium env)
             training.py (train / resume / fine-tune)   evaluation.py (metrics, GIFs, sweeps)
             viewer.py (scene, HUD, cameras)   play.py (keyboard session)
             plotting.py   runs.py (run directories)   cli.py (shared env flags)
scripts/     train, evaluate, play, sweep, plot_run, list_runs, report,
             check_setup, sac_pendulum, inspect_robot
tests/       robot, env (incl. a recorded rollout that pins the dynamics), training,
             evaluation, runs, cli
docs/        ROADMAP, ENV_SPEC, DECISIONS, EXPERIMENTS, LEARNING_LOG, media/
```

## Known limits

- The gait is a fast shuffle (7-9 steps per second per foot) that leans on two legs more than
  the others. Nothing in the reward asks for a natural stride.
- Heading corrections are slow (about 10 deg/s) and settle a few degrees short of the target,
  because the straightness bonus also penalizes turning.
- Pushes while standing still or creeping (targets under 0.2 m/s) cause most of the remaining
  falls.
- One training seed per stage. Results on other seeds are untested.
- Sim only: the policy reads the true base velocity, which a real robot would have to estimate.
