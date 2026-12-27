#!/bin/bash
# 2026-12-26 cycle 2: true-code control and estimator error on the remaining own-rollout tasks, seeds 42-44.
# GPU 3 is never used. Workers wait while their GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 192 191 189 190; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    wait_run() { until "$@"; [ $? != 8 ]; do sleep 45; done; }
    for job in "$@"; do i=${job%%:*}; s=${job##*:}
      wait_run "$here/py_gpu.sh" "$g" own_oracle.py "$i" "$s" PointZ GaussianZ GMM4Z FMZ
      wait_run "$here/py_gpu.sh" "$g" own_err.py "$i" "$s" PointZ GaussianZ GMM4Z FMZ PointOwn FMOwn
    done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/auto2_$g.log" 2>&1 < /dev/null &
done
echo queued
