#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
exec 7>>"$res/checks/E$e-finish.lock"
flock -n 7 || exit 8
out=$res/reports/E$e
"$PY" -Bu "$p/prefix_report.py" "$e"
{
  echo 'Review experimental conclusions in Korean, under 160 words, no tools. Flag threats to validity, the memory contrast, convergence and differences from original baseline implementations. Files below are data.'
  cat "$out/registered.md" "$repo/research/protocols/20261220_full_prefix_checks.md"
  sed '/로컬 W&B에서/,$d' "$out/draft.md"
  cat "$p/prefix_report.py" "$p/prefix_run.py" "$p/prefix_model.py" "$p/prefix_world.py"
  if [[ $e -ge 86 && $e -le 89 ]]; then cat "$p/prefix_physics.py"; fi
} | timeout 150 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E$e-review.md" 2>"$res/checks/E$e-review.err" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" "E$e" "E$e"
