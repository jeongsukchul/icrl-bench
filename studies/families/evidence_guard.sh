#!/bin/bash
source "$(dirname "$0")/env.sh"
id=$1
[[ "$id" =~ ^(16[5-9]|17[012])$ ]]
exec 4>>"$res/logs/E$id-guard.lock"
flock -n 4 || exit 8
# Wait for the active publishing process to release its lock before any recovery.
flock -w 43200 "$res/logs/E$id-completion.lock" true || exit 8
[[ ! -f "$res/reports/E$id.md" ]] || exit 0
[[ ! -e "$res/STOP" && ! -e "$res/PAUSE" ]] || exit 8
if [[ -s "$res/reports/E$id/check.json" && -s "$res/checks/E$id-review.md" ]]; then
  "$PY" "$p/finalize.py" "E$id" "E$id"
else
  bash "$p/evidence_finish.sh" "$id"
fi
