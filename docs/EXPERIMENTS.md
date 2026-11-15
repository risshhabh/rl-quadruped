# Experiments

One row per training run. One change per run, compared with the previous run.
Logs and checkpoints in `runs/<run_id>/`.

| run_id | date | stage | algo | seed | steps | one change vs previous | result | notes |
|--------|------|-------|------|------|-------|------------------------|--------|-------|
| 20261115-1333_sac_pendulum_s0 | 2026-11-15 | 1 | SAC | 0 | 20k | baseline (SB3 defaults, Pendulum-v1) | -117.7 +/- 82.0 (random -1225) PASS | 184 s CPU |
| 20261115-1336_sac_pendulum_s1 | 2026-11-15 | 1 | SAC | 1 | 20k | seed only; eval env wrapped in Monitor | -144.1 +/- 70.3 (random -1248) PASS | 182 s CPU |
