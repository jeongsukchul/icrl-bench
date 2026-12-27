#!/bin/bash
source "$(dirname "$0")/env.sh"
seed="$1"; shift
for l in "$@"; do
  log="$res/logs/E173-$seed-L$l-$(date +%s)"
  exec 9>>"$res/logs/E173-$seed-$l.lock"
  flock -n 9 || exit 8
  "$PY" "$p/length_route.py" "$seed" "$l" >"$log.log" 2>&1 && rc=0 || rc=$?
  echo "$rc" >"$log.rc"
  echo "$(date -Is) $seed $l $rc"
  exec 9>&-
done
