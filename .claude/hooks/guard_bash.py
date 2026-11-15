#!/usr/bin/env python3
"""PreToolUse (Bash): block destructive commands. Exit 2 = block, stderr goes back to Claude."""

import json
import re
import sys

BLOCKED = [
    # rm only at command position (line start or after ; & |), so commit messages don't match.
    (
        r"(^|[;&|]|\n)\s*(sudo\s+)?rm\b[^;&|\n]*\bruns\b",
        "deleting runs/ (training logs/checkpoints)",
    ),
    (r"\bgit\s+push\b[^;&|]*(--force\b|--force-with-lease\b|\s-f\b)", "git push --force"),
    (r"\bgit\s+reset\b[^;&|]*--hard\b", "git reset --hard"),
]

cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
for pattern, why in BLOCKED:
    if re.search(pattern, cmd):
        print(f"Blocked by guard_bash.py: {why}. Ask the user to run it.", file=sys.stderr)
        sys.exit(2)
sys.exit(0)
