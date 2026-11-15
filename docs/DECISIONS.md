# Decisions

Don't change these without saying why. When one changes, fill in "Changed".

| Decision | Why | Changed |
|----------|-----|---------|
| PyBullet physics wrapped in a Gymnasium env (no old `gym`, no `pybullet_envs`) | Gymnasium is the maintained API that SB3 expects; pybullet_envs is unmaintained | |
| SB3 SAC is the main algorithm | Off-policy + replay buffer = sample-efficient for continuous control | |
| PPO with 8 parallel envs only as a later comparison; no DQN | PPO is on-policy (needs more samples); DQN needs discrete actions | |
| Action: 12 values in [-1,1]; target = standing pose + 0.3*action | Residual around a stable pose keeps early random actions safe | |
| Explicit PD: torque = kp*(target-q) - kd*qdot, clipped to motor limit; default velocity motors disabled first | We control the low-level loop, so it's visible and tunable | |
| Physics 500 Hz, policy 50 Hz (10 physics steps per action), 1000-step episodes (20 s) | Stable contact sim; realistic control rate | |
| Obs in body frame, scaled to ~[-1,1]: gravity dir, base lin/ang vel, joint angle - standing pose, joint vel, prev action, v_cmd | Body frame makes the policy independent of heading; scaling helps the network | |
| Reward: exp(-(vx-v_cmd)^2/0.25) + straightness - small penalties (tilt, height, bounce, torque, action jerk); net positive per step; every term logged in `info["reward_terms"]` | Positive reward avoids learning to fall early to end the episode | |
| terminated: height < 0.15 m, tilt > 60 deg, trunk-ground contact. Time limit = truncated | Value bootstrapping must stop only at true failure | |
| Motors mapped by joint name, never index | URDF has fixed joints between motors; indices are fragile | |
| Standing pose hip 0 / upper 0.9 / lower -1.8 rad; kp 100, kd 2 | Starting values; verify in Stage 2 | |
| Every script takes `--seed`; training uses p.DIRECT, only inspect/eval use p.GUI | Reproducibility; GUI is slow | |
| CPU training | MPS gives no speedup for small MLPs | |
| torch from conda-forge, not pip | pip torch's bundled libomp clashes with conda numpy (OMP Error #15) | 2026-11-15, Stage 0 |
| Stage 3 exit check uses pushes + reset noise and a zero-action baseline | Zero action stands forever without perturbations, so 'survives 9/10' would prove nothing; 'beat zero action on return' alone is ~impossible at v_cmd=0 | 2026-11-15, before Stage 2 (user caught it) |
