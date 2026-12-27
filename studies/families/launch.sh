#!/bin/bash
source "$(dirname "$0")/env.sh"
tag=$1
shift
f="$res/logs/$tag-$(date +%s)"
nohup setsid bash -c 'f=$1;shift; exec 6>>"$f.single"; flock -n 6 || exit 8; date -Is; "$@"; rc=$?; echo "$rc" > "$f.rc"; date -Is; exit "$rc"' _ "$f" "$@" >"$f.log" 2>&1 </dev/null &
echo "$! $f"
