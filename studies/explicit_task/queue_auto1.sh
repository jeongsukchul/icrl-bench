#!/bin/bash
# 2026-12-25 cycle 1. (D) diagnostics on Navigation / DarkPoint / DarkPointCorners: true-code control and estimator
# error for the history-blind arms. (S) seeds 45, 46 for the rerun control and five history-blind arms on all 8 tasks.
# GPU 3 is never used. Workers wait while their GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 194 178 179; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="D$i:$s "; n=$((n+1)); done; done
for i in 192 191 177 189 178 179 190 194; do for s in 45 46; do g=${gpus[$((n % 7))]}; q[$g]+="S$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    wait_run() { until "$@"; [ $? != 8 ]; do sleep 45; done; }
    for job in "$@"; do k=${job:0:1}; j=${job:1}; i=${j%%:*}; s=${j##*:}
      if [ $k = D ]; then
        wait_run "$here/py_gpu.sh" "$g" own_oracle.py "$i" "$s" PointZ GaussianZ GMM4Z FMZ
        wait_run "$here/py_gpu.sh" "$g" own_err.py "$i" "$s" PointZ GaussianZ GMM4Z FMZ PointOwn FMOwn
      else wait_run "$here/job.sh" "$g" "$i" "$s" ASTEROIDRe PointZ GaussianZ GMM4Z FMZ PointVBZ; fi
    done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/auto1_$g.log" 2>&1 < /dev/null &
done
echo queued
