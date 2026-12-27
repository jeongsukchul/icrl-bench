#!/bin/bash
source "$(dirname "$0")/env.sh"
for k in 12 18 24;do
  for i in {1..320};do
    count=$(find "$res/raw" -name 'E68-*.npz'|wc -l)
    [[ $count -ge $k ]] && break
    sleep 10
  done
  test "$count" -ge "$k"
  "$PY" -Bu "$p/e68_progress.py"
done
