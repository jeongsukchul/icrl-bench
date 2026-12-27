#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1; seed=$2
exec 8>>"$res/logs/E$e-$seed.lock"
flock -n 8 || exit 8
taskset -c 56-79 nice -n 10 "$PY" -Bu "$p/commit_transfer.py" "$e" "$seed"
