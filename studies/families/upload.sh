#!/bin/bash
source "$(dirname "$0")/env.sh"
pids=()
for i in 0 1 2; do
 "$PY" -Bu -c "import results as r;r.publish('$1',$i,3)" &
 pids+=("$!")
done
rc=0
for f in "${pids[@]}"; do wait "$f" || rc=1;done
exit "$rc"
