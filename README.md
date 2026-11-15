# rl-quadruped

Teaching a simulated Unitree A1 quadruped to walk forward with Soft Actor-Critic (SAC),
using PyBullet wrapped in a Gymnasium env and Stable-Baselines3.

**Result:** after 300k steps (~36 min on a laptop CPU), the SAC policy walks at
**0.496 m/s** toward a 0.5 m/s command with **0/10 falls** (20/20 on held-out seeds).

## How it works

- **Robot:** `a1/a1.urdf` from `pybullet_data`, 12 motors mapped by joint name.
- **Control:** policy runs at 50 Hz, physics at 500 Hz. Actions in [-1, 1] are offsets from the
  standing pose (`target_q = stand + 0.3 * action`) tracked by a PD controller
  (kp 100, kd 2), clipped to URDF effort limits.
- **Observation (46-D, body frame):** gravity direction, base linear/angular velocity,
  joint angles and velocities, previous action, speed command.
- **Reward:** `exp(-(vx - v_cmd)^2 / 0.25)` for tracking the speed command, plus a small
  straightness bonus and penalties for tilt, height error, bounce, torque, and jerky actions.
  Every term is reported in `info["reward_terms"]`.
- **Episode end:** `terminated` on a fall (height < 0.15 m, tilt > 60°, trunk contact);
  `truncated` at 1000 steps (20 s).

Full contract: [`docs/ENV_SPEC.md`](docs/ENV_SPEC.md).

## Progress

| Stage | Goal | Result |
|-------|------|--------|
| 0 | Setup check | passes |
| 1 | SAC on Pendulum-v1 | -118 / -144 (random ~-1200) |
| 2 | Robot wrapper holds standing pose 10 s | passes (`tests/test_robot.py`) |
| 3 | Stand under random 1.1 m/s pushes | 9/10 survive, return 1136 vs zero-action 555 |
| 4 | Walk at v_cmd = 0.5 m/s | 0.496 m/s, 0/10 falls |
| 5 | Optional: PPO vs SAC, TQC/CrossQ, domain randomization, MuJoCo port | — |

Details: [`docs/ROADMAP.md`](docs/ROADMAP.md), run log in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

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

```bash
# Train (outputs to runs/<run_name>/: model.zip, checkpoints, TensorBoard logs)
python3 scripts/train.py --algo sac --seed 0 --steps 300000 --v-cmd 0.5 --push-speed 0 --run-name walk

# Evaluate a trained model (add --gui to watch it)
python3 scripts/evaluate.py --policy runs/walk/model.zip --v-cmd 0.5 --push-speed 0 --gui

# Baselines: --policy zero (hold standing pose) or --policy random
python3 scripts/evaluate.py --policy zero

# Inspect joints with GUI sliders
python3 scripts/inspect_robot.py

# Tests, lint, logs
python3 -m pytest -q
ruff check . && ruff format --check .
tensorboard --logdir runs
```

## Layout

```
quadruped/   robot.py (A1 wrapper, PD control), env.py (Gymnasium env), evaluation.py
scripts/     check_setup, sac_pendulum, inspect_robot, train, evaluate
tests/       test_robot.py, test_env.py
docs/        ROADMAP, ENV_SPEC, DECISIONS, EXPERIMENTS, LEARNING_LOG
```
