#!/bin/bash
source "$(dirname "$0")/env.sh"
i="$1"; s="$2"
exec 9>>"$res/logs/E$i-$s.lock"
flock -n 9 || exit 8
log="$res/logs/E$i-$s-matched-$(date +%s)"
start=$((36+((i-175)*3+s-42)*3))
taskset -c "$start-$((start+2))" "$PY" -Bu "$p/length_match.py" "$s" "$i" >"$log.log" 2>&1 && rc=0 || rc=$?
echo "$rc" >"$log.rc"
exit "$rc"
