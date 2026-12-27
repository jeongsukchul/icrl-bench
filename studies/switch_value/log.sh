#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
o=runs/track_a_1215/switch_value_1217
for i in 0 1 2; do
  nohup setsid bash -c 'export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; for e in "${@:2}"; do "$HOME/miniconda3/envs/f1/bin/python" -Bu studies/switch_value/record.py "$e" "$1" 3 || exit 1; done' _ "$i" "$@" > "$o/logs/wb-$1-$i.log" 2>&1 </dev/null &
done
