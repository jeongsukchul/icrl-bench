#!/bin/bash
# usage: job.sh <gpu index> <experiment> <seed> <arm>... ; runs the arms one after another on that GPU.
# Start only on a GPU with no compute process. Outputs stay in this folder.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp TMP=$work/tmp TEMP=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache
mkdir -p "$OWN_OUT/logs" "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
gpu=$1; i=$2; s=$3; shift 3
[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU $gpu is in use"; exit 8; }
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) JAX_PLATFORMS=cuda,cpu
cd "$here"
for arm in "$@"; do "$PY" -u own_run.py "$i" "$s" "$arm" || echo "FAILED E$i $s $arm rc=$?"; done
