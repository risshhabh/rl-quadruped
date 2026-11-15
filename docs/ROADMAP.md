# Roadmap

Current stage: 2 — Robot wrapper + inspect_robot.py

Don't start a stage until the previous exit check passes.

| # | Stage | Exit check | Status |
|---|-------|-----------|--------|
| 0 | Setup: `scripts/check_setup.py` imports everything, loads the A1 | prints `ALL CHECKS PASSED` | done 2026-11-15 |
| 1 | SAC on Pendulum-v1 | mean return > -250 (random ~ -1200) | done 2026-11-15 (-118, -144 on 2 seeds) |
| 2 | Robot wrapper + `scripts/inspect_robot.py` (GUI slider per joint) | holds standing pose 10 s sim time with zero action | in progress |
| 3 | Env with v_cmd=0 + `scripts/train.py` + `scripts/evaluate.py` | passes SB3 `check_env`; SAC @100k steps survives 9/10 episodes | |
| 4 | v_cmd=0.5 | forward speed > 0.3 m/s and < 20% falls over 10 eval episodes | |
| 5 | Optional: PPO (8 envs) vs SAC, TQC/CrossQ, physics randomization, MuJoCo port | — | |
