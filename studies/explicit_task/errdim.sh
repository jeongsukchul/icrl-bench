#!/bin/bash
# CPU only: per-dimension estimator error on HiddenRoute for seeds 42-44 in parallel.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OWN_SMOKE=1
cd "$here"
for s in 42 43 44; do "$PY" -u own_err.py 189 $s PointOwn FMOwn FMFixOwn GaussianOwn GMM4Own PointZ FMZ FMFixZ GaussianZ GMM4Z PointNoiseOwn PointNoiseZ 2>&1 | grep -v "^$\|Skipped" & done; wait; echo "errdim done"
