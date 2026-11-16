# Experiments

One row per training run. One change per run, compared with the previous run.
Logs and checkpoints in `runs/<run_id>/`.

| run_id | date | stage | algo | seed | steps | one change vs previous | result | notes |
|--------|------|-------|------|------|-------|------------------------|--------|-------|
| 20261115-1333_sac_pendulum_s0 | 2026-11-15 | 1 | SAC | 0 | 20k | baseline (SB3 defaults, Pendulum-v1) | -117.7 +/- 82.0 (random -1225) PASS | 184 s CPU |
| 20261115-1336_sac_pendulum_s1 | 2026-11-15 | 1 | SAC | 1 | 20k | seed only; eval env wrapped in Monitor | -144.1 +/- 70.3 (random -1248) PASS | 182 s CPU |
| 20261115-1355_sac_s3base_s0 | 2026-11-15 | 3 | SAC | 0 | 100k | first robot run: SB3 defaults, v_cmd=0, push 1.1 m/s, reset noise 0.1 | PASS: 1136 +/- 37, survived 9/10 (zero 555, 1/10; random 87, 0/10). Held-out 20 eps (seed 20000): 19/20, 1083 | 19 min CPU. Crouches ~3 cm (height term -0.008/step) for stability |
| 20261115-1418_sac_s4walk_s0 | 2026-11-15 | 4 | SAC | 0 | 300k | Stage 4 config: v_cmd 0.5, pushes off (speed check already rules out standing), action_rate 0.01 | PASS: 0.496 m/s, 10/10 survived, return 1228 (zero 614 @ 0 m/s; random 31, 1/10). Held-out 20: 0.493 m/s, 20/20. Drift 1.7 m / 14 deg yaw | 36 min CPU. At 100k: 0.339 m/s but curving (7 m drift, 78 deg). With 1.1 m/s pushes (untrained): 1/10 |
| 20261115-1653_sac_s5push_s0 | 2026-11-15 | 5a | SAC | 0 | 35k of 300k | pushes ON in training (1.1 m/s), otherwise the Stage 4 config | ABORTED at 35k steps: 45 steps/s (normally ~140) | Laptop on battery in low power mode, and three jobs fighting for 4 fast cores. Was learning (velocity term 0.91, episode length 550). Relaunched alone-ish below |
| 20261115-1653_ppo_s5ppo_s0 | 2026-11-15 | 5p | PPO | 0 | 700k of 5M | algorithm: PPO (8 envs, SB3 defaults) on the Stage 4 config | ABORTED at 700k steps: 870 steps/s | Same contention; wall-clock numbers would have been meaningless. At 690k: velocity term 0.92, episode length 896 |
| 20261115-1724_sac_s5push_s0 | 2026-11-15 | 5a | SAC | 0 | 300k | pushes ON in training (1.1 m/s), otherwise the Stage 4 config. First run on the new train.py (periodic eval; env dynamics pinned by the golden-rollout test) | running | exit check: under 1.1 m/s pushes survive >= 8/10 and body-frame speed > 0.3 m/s. 2 torch threads, shares the machine with the PPO run |
| 20261115-1724_ppo_s5ppo_s0 | 2026-11-15 | 5p | PPO | 0 | 3M | algorithm: PPO (8 envs in one process, SB3 defaults) on the Stage 4 config (v_cmd 0.5, pushes off) | running | side study, no gate. Compare with 20261115-1418_sac_s4walk_s0. 1 torch thread, eval every 100k |
