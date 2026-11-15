# rl-quadruped

Train a Unitree A1 (`a1/a1.urdf` from pybullet_data) to walk forward in PyBullet with SAC.
Current stage and exit checks: `docs/ROADMAP.md`. Design choices: `docs/DECISIONS.md`.
Env contract (obs/action/reward/termination): `docs/ENV_SPEC.md`. Run log: `docs/EXPERIMENTS.md`. Notes: `docs/LEARNING_LOG.md`.

## How to work in this repo
- I'm learning RL, robot sim, and Claude Code. Work autonomously through the stages;
  don't quiz me or wait for approval between stages.
- Keep diffs small. Run everything you write.
- Don't start the next stage until the current exit check passes. Update `Current stage:` in ROADMAP.
- Run the `rl-reviewer` subagent before every training run. Log one row per run in EXPERIMENTS.md.
- Commit after each passing step.
- End of each stage: append to `docs/LEARNING_LOG.md`: what was built, key concepts in plain
  language, what broke and how it was fixed, and the check questions you'd have asked (with answers).
- Only stop and ask me if: you want to change DECISIONS.md, you need my screen (GUI),
  or you're stuck after 3 real attempts.
- New package needed? That counts as asking: tell me, then add it to requirements.txt.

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
- Training: `python3 scripts/train.py --algo sac --seed N --steps N --run-name <run_id>` in the
  background. Claude starts runs itself in Stages 3-4 (after rl-reviewer + an EXPERIMENTS row);
  `/train` is the user's shortcut for the same steps. Outputs go to `runs/<run_id>/`.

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
