# Roadmap

Current stage: 6 — optional (Stage 5 complete)

Don't start a stage until the previous exit check passes.

| # | Stage | Exit check | Status |
|---|-------|-----------|--------|
| 0 | Setup: `scripts/check_setup.py` imports everything, loads the A1 | prints `ALL CHECKS PASSED` | done 2026-11-15 |
| 1 | SAC on Pendulum-v1 | mean return > -250 (random ~ -1200) | done 2026-11-15 (-118, -144 on 2 seeds) |
| 2 | Robot wrapper + `scripts/inspect_robot.py` (GUI slider per joint) | holds standing pose 10 s sim time with zero action | done 2026-11-15 (`tests/test_robot.py`) |
| 3 | Env with v_cmd=0 + `scripts/train.py` + `scripts/evaluate.py` | passes SB3 `check_env`; random + zero-action baselines measured; eval has pushes + reset noise tuned so zero action falls >= 5/10; under those, SAC @100k survives >= 9/10 AND mean return >= zero action's | done 2026-11-15 (9/10, 1136 vs zero 555; held-out 19/20) |
| 4 | v_cmd=0.5 | forward speed > 0.3 m/s and < 20% falls over 10 eval episodes | done 2026-11-15 (0.496 m/s, 0/10 falls; held-out 20/20) |
| 5a | Robust walk: v_cmd=0.5 trained under 1.1 m/s pushes | under 1.1 m/s eval pushes: survives >= 8/10 AND forward speed (body frame) > 0.3 m/s. The Stage 4 walker survives 1/10 | done 2026-11-15 (10/10, 0.479 m/s; held-out 20/20) |
| 5b | Speed-conditioned walker: v_cmd drawn from [0, 0.8] m/s per episode and re-drawn mid-episode | one model, no pushes, at each v_cmd in {0, 0.2, 0.4, 0.6, 0.8}: \|forward speed - v_cmd\| < 0.1 m/s and >= 9/10 survive; and it still passes the 5a check at v_cmd=0.5 | done 2026-11-15 (worst speed error 0.07 m/s, 10/10 at every speed; 5a check 10/10) |
| 5d | Heading hold: heading error observed and rewarded (47-D), start heading turned by up to 1 rad | with 1.1 m/s pushes over 10 episodes: mean heading error < 15 deg (it includes the turned start) AND world-x speed within 0.1 m/s of forward speed; still survives >= 9/10 | done 2026-11-15 (8 deg, world-x 0.489 vs forward 0.497 m/s, 10/10) |
| 5c | Physics randomization: friction, payload, motor strength re-drawn every episode | on 20 held-out episodes with randomized physics + pushes: survives >= 18/20, and no worse than the 5d model under the same conditions | done 2026-11-15 (19/20 at 300k vs 5d's 18/20; failed 17/20 at 150k) |
| 5p | Side study (no gate): PPO with 8 envs vs SAC on the Stage 4 task at equal wall-clock | comparison logged in EXPERIMENTS.md | done 2026-11-15 (same result, 10x the steps, similar wall-clock) |
| 6 | Optional, each needs a sign-off first: a gait term in the reward (stride is a fast 8 Hz shuffle), TQC/CrossQ (new package `sb3-contrib`), MuJoCo port (new package) | — | |

Why two baselines: zero action = PD holds the standing pose, which Stage 2 proves stands forever.
Without perturbations, Stage 3 would pass with no learning. Random actions are the floor.

Why 5a-5b measure forward speed in the body frame: until 5d the policy can't observe its heading, so a
push that turns the robot permanently changes the direction it walks. World-x progress then
measures how lucky the pushes were, not how well the speed command is tracked. Eval still
reports world-x speed, sideways drift, and final yaw next to it.
