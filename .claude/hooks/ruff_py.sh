#!/bin/zsh
# PostToolUse (Edit|Write): format and lint-fix the edited file if it's Python.
file=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))')
[[ "$file" == *.py && -f "$file" ]] || exit 0
ruff=$(command -v ruff || echo /opt/homebrew/Caskroom/miniconda/base/envs/quadruped/bin/ruff)
"$ruff" format --quiet "$file"
"$ruff" check --fix --quiet "$file" >&2 || true
exit 0
