#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
shift
for s in "$@"; do
 (
  exec 8>>"$res/logs/E$e-$s.lock"
  flock -n 8 || exit 8
  nice -n 10 "$PY" -Bu "$p/screen_fit.py" "$e" "$s"
 ) || exit $?
done
