#!/bin/bash
# usage: why.sh <gpu index> <seed> : HiddenRoute controls for the dependence on the code, then errors and z=0 controls.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
g=$1; s=$2; new="PointNoiseOwn PointNoiseZ FMFixOwn FMFixZ"; all="PointOwn GaussianOwn GMM4Own FMOwn PointZ GaussianZ GMM4Z FMZ $new"
until "$here/job.sh" "$g" 189 "$s" $new; [ $? != 8 ]; do sleep 20; done
source "$here/../families/env.sh"
export OWN_OUT=$work/out TMPDIR=$work/tmp TMP=$work/tmp TEMP=$work/tmp JAX_COMPILATION_CACHE_DIR=$work/cache OWN_SMOKE=1
cd "$here"
until [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 20; done
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader) JAX_PLATFORMS=cuda,cpu
"$PY" -u own_err.py 189 "$s" $all 2>&1 | grep -v "^$\|Skipped"
"$PY" -u own_zero.py 189 "$s" PointZ GaussianZ GMM4Z FMZ $new 2>&1 | grep -v "^$\|Skipped"
echo "why $s done"
