#!/bin/bash
# CPU-only: zero.sh <experiment> <arm>...  (seeds 42-44 in parallel)
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OWN_SMOKE=1
cd "$here"; i=$1; shift
for s in 42 43 44; do "$PY" -u own_zero.py "$i" "$s" "$@" 2>&1 | grep -v "^$\|Skipped" & done; wait; echo "zero $i done"
