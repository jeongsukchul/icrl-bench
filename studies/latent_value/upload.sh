#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
p=studies/latent_value
r=runs/track_a_1215/latent_value_1218
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 0 1 2 3;do
    "$HOME/miniconda3/envs/f1/bin/python" -Bu "$p/record.py" "$1" "$i" 4 >>"$r/logs/wb-$1-$i.log" 2>&1 &
    slots[i]=$!
done
ok=0
for pid in "${slots[@]}";do wait "$pid" || ok=1;done
exit "$ok"
