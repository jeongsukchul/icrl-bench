#!/bin/bash
# usage: zero_gpu.sh <gpu index> <experiment> <seed> <arm>... ; z=0 control on a GPU with no compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp TMP=$work/tmp TEMP=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache
gpu=$1; i=$2; s=$3; shift 3
[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU $gpu is in use"; exit 8; }
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) JAX_PLATFORMS=cuda,cpu
cd "$here"; "$PY" -u own_zero.py "$i" "$s" "$@" 2>&1 | grep -v "^$\|Skipped"; echo "zero $i $s done"
