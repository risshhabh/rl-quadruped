---
name: teach
description: Explain an RL / robot-sim / Claude Code concept using this repo's code, then quiz me.
argument-hint: <topic>
---

Teach me: $ARGUMENTS

1. Find where this concept shows up in this repo (code, docs/ENV_SPEC.md, docs/DECISIONS.md).
   Reference it as `path:line`. If it's not in the repo yet, say so and use a tiny
   sketch in this repo's style.
2. Explain it in under ~250 words: the intuition first, then the math or API only if needed,
   then what goes wrong in this project if it's done wrong.
3. If a quick runnable demo helps (a few lines of python3), run it and show the output.
4. Ask 2-3 quiz questions, from recall to applying it to this project. Wait for my answers.
   Then grade them briefly and fix any misconceptions.
