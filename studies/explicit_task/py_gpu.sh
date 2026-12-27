#!/bin/bash
# usage: py_gpu.sh <gpu index> <script.py> <args>... ; runs one evaluation script on a GPU with no compute process (exit 8 if busy).
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp TMP=$work/tmp TEMP=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache OWN_SMOKE=1
gpu=$1; script=$2; shift 2
[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU $gpu is in use"; exit 8; }
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) JAX_PLATFORMS=cuda,cpu
cd "$here"; "$PY" -u "$script" "$@" 2>&1 | grep -v "^$\|Skipped"; echo "$script $* done"
