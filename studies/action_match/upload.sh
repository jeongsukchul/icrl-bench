#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
r=runs/track_a_1215/action_match
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -f "$r/reports/$1/independent.json"
for i in 0 1 2 3; do
  "$HOME/miniconda3/envs/f1/bin/python" -Bu studies/action_match/publish_results.py "$i" 4 >> "$r/logs/wb-$1-$i.log" 2>&1 &
  slots[$i]=$!
done
rc=0
for pid in "${slots[@]}";do wait "$pid" || rc=1;done
exit "$rc"
