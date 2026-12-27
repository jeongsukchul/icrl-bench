#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
v=runs/track_a_1215/action_match
exec 8>>"$v/await.lock"
flock -n 8
for _ in {1..330}; do
  test ! -e "$v/STOP" || exit 8
  if grep -Eq '"done": 20,' "$v/status.json" && grep -Eq '"active": \{\}' "$v/status.json" && grep -Eq '"failures": \{\}' "$v/status.json";then
      exec bash studies/action_match/finish.sh
  fi
  sleep 4
done
exit 1
