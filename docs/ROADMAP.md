# Roadmap

Current stage: 5 — optional (core goal reached)

Don't start a stage until the previous exit check passes.

| # | Stage | Exit check | Status |
|---|-------|-----------|--------|
| 0 | Setup: `scripts/check_setup.py` imports everything, loads the A1 | prints `ALL CHECKS PASSED` | done 2026-11-15 |
| 1 | SAC on Pendulum-v1 | mean return > -250 (random ~ -1200) | done 2026-11-15 (-118, -144 on 2 seeds) |
| 2 | Robot wrapper + `scripts/inspect_robot.py` (GUI slider per joint) | holds standing pose 10 s sim time with zero action | done 2026-11-15 (`tests/test_robot.py`) |
| 3 | Env with v_cmd=0 + `scripts/train.py` + `scripts/evaluate.py` | passes SB3 `check_env`; random + zero-action baselines measured; eval has pushes + reset noise tuned so zero action falls >= 5/10; under those, SAC @100k survives >= 9/10 AND mean return >= zero action's | done 2026-11-15 (9/10, 1136 vs zero 555; held-out 19/20) |
| 4 | v_cmd=0.5 | forward speed > 0.3 m/s and < 20% falls over 10 eval episodes | done 2026-11-15 (0.496 m/s, 0/10 falls; held-out 20/20) |
| 5 | Optional: PPO (8 envs) vs SAC, TQC/CrossQ, physics randomization, MuJoCo port | — | |

Why two baselines: zero action = PD holds the standing pose, which Stage 2 proves stands forever.
Without perturbations, Stage 3 would pass with no learning. Random actions are the floor.
