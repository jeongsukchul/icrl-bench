#!/bin/bash
# CPU-only diagnostics for finished FMOwn models: probe.sh <experiment> <seed>...
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
cd "$here"; i=$1; shift
for s in "$@"; do "$PY" -u own_probe.py "$i" "$s" 2>&1 | grep -v "^$\|Skipped"; done
