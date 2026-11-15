# Experiments

One row per training run. One change per run, compared with the previous run.
Logs and checkpoints in `runs/<run_id>/`.

| run_id | date | stage | algo | seed | steps | one change vs previous | result | notes |
|--------|------|-------|------|------|-------|------------------------|--------|-------|
| 20261115-1333_sac_pendulum_s0 | 2026-11-15 | 1 | SAC | 0 | 20k | baseline (SB3 defaults, Pendulum-v1) | -117.7 +/- 82.0 (random -1225) PASS | 184 s CPU |
| 20261115-1336_sac_pendulum_s1 | 2026-11-15 | 1 | SAC | 1 | 20k | seed only; eval env wrapped in Monitor | -144.1 +/- 70.3 (random -1248) PASS | 182 s CPU |
| 20261115-1355_sac_s3base_s0 | 2026-11-15 | 3 | SAC | 0 | 100k | first robot run: SB3 defaults, v_cmd=0, push 1.1 m/s, reset noise 0.1 | PASS: 1136 +/- 37, survived 9/10 (zero 555, 1/10; random 87, 0/10). Held-out 20 eps (seed 20000): 19/20, 1083 | 19 min CPU. Crouches ~3 cm (height term -0.008/step) for stability |
