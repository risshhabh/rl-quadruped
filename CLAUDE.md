# rl-quadruped

Train a Unitree A1 (`a1/a1.urdf` from pybullet_data) to walk forward in PyBullet with SAC.
Current stage and exit checks: `docs/ROADMAP.md`. Design choices: `docs/DECISIONS.md`.
Env contract (obs/action/reward/termination): `docs/ENV_SPEC.md`. Run log: `docs/EXPERIMENTS.md`.

## How to work with me
- I'm learning RL, robot sim, and Claude Code. Teach as you go.
- Before each new module: a 3-5 bullet plan and the ONE concept I need.
- Keep diffs small. Run everything you write and show the result.
- End each stage with a short summary and one question to check my understanding.
- Don't start the next stage until the current exit check passes. Update `Current stage:` in ROADMAP.
- Don't change anything in DECISIONS.md without telling me why first.
- New package needed? Tell me, then add it to requirements.txt.
- Run the `rl-reviewer` subagent before every long training run.

## Stack
- Env: conda env `quadruped` at `/opt/homebrew/Caskroom/miniconda/base/envs/quadruped`
  (Python 3.11). Use `python3` / `pip3`; confirm `which python3` points into that env.
- PyBullet (conda-forge) wrapped in a Gymnasium env. Stable-Baselines3 (SAC main; PPO later).
- torch on CPU only (MPS gives no speedup for small MLPs). TensorBoard for logs. pytest, ruff.

## Commands
- Setup check: `python3 scripts/check_setup.py --seed 0`
- Stage 1 SAC sanity check: `python3 scripts/sac_pendulum.py --seed 0` (~3 min)
- Tests: `python3 -m pytest -q` (Stage 2 exit check: `tests/test_robot.py`)
- Inspect joints (GUI): `python3 scripts/inspect_robot.py` (`--headless --duration 3` to smoke-test)
- Package: `quadruped/` installed editable (`pip3 install -e . --no-deps`); robot in `quadruped/robot.py`
- Lint/format: `ruff check --fix . && ruff format .` (runs automatically on edited .py files)
- Logs: `tensorboard --logdir runs`
- Training: use `/train` (only the user starts it). Outputs go to `runs/<run_id>/`.

## Conventions
- Every script takes `--seed`. Seed python, numpy, torch, and the env.
- Training uses `p.DIRECT`. Only inspect/eval scripts use `p.GUI`.
- Map motors by joint NAME, never by index (A1 has fixed joints between motors).
- `terminated` = fell (height < 0.15 m, tilt > 60 deg, trunk touches ground).
  `truncated` = time limit. Never mix them up; SAC bootstraps on truncated, not terminated.
- Every reward term goes in `info["reward_terms"]`. Keep reward net positive per step.
- One change per training run; log each run as one row in EXPERIMENTS.md.

## Known pitfalls
- Never `pip3 install pybullet` or `torch`: they must come from conda-forge. pip torch ships its own
  libomp; with conda numpy that aborts with `OMP: Error #15`. Don't "fix" it with KMP_DUPLICATE_LIB_OK.
- Without `conda activate quadruped`, macOS `python3` is the system Python with no packages.
- PyBullet joints start with velocity motors on. Disable them
  (`setJointMotorControlArray(..., VELOCITY_CONTROL, forces=[0]*12)`) before applying torques.
- A1 URDF effort limits: hip 20 Nm, upper/lower 55 Nm. Clip PD torque to these.
- Joint limits: hip +-0.80, upper -1.05..4.19, lower -2.70..-0.92 rad.
- `runs/` is gitignored and protected by a hook; don't delete it.
