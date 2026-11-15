---
name: train
description: Launch a logged training run and record it in docs/EXPERIMENTS.md.
argument-hint: <algo> <stage> --seed N [--steps N] [extra args]
disable-model-invocation: true
---

Launch one training run. Arguments: $ARGUMENTS

`scripts/train.py` is built in Stage 3. If it doesn't exist yet, say so and stop.

1. Check that `which python3` points into the `quadruped` conda env.
2. Ask whether `rl-reviewer` has run on the current env/reward code since the last change.
   If not, run that subagent first and show its findings. Stop if it reports a blocking bug.
3. Read the last row of `docs/EXPERIMENTS.md`. State the ONE change this run makes versus
   that run. If more than one thing changed, say so and ask before continuing.
4. Pick `run_id = <YYYYMMDD-HHMM>_<algo>_<short-change>_s<seed>`.
5. Start it in the background with p.DIRECT and logs in `runs/<run_id>/`:
   `python3 scripts/train.py --algo <algo> --seed <seed> --run-name <run_id> ...`
6. Append a row to `docs/EXPERIMENTS.md` (result = "running").
7. Tell me how to watch it: `tensorboard --logdir runs`, and which curves matter
   (`rollout/ep_rew_mean`, `rollout/ep_len_mean`, and the reward_terms).
8. When the run finishes, fill in the result column with the eval numbers.
