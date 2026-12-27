#!/bin/bash
# 2026-12-26 cycle 3: one-factor estimator diagnosis on PointZ (HiddenRoute, DarkPointCorners, Room40; seeds 42-44).
# u4 = 4x updates, d1 = estimator loss on random shorter prefixes, a1 = larger estimator, w10 = 10x estimator loss weight,
# b4 = 4x tasks per stage (with a b4 rerun of the history-policy control), and b4,d1,a1 combined. Then estimator error.
# GPU 3 is never used. Workers wait while their GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(1 2 4 5 6 7 0); n=0; declare -A q
for i in 192 189 179; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
arms="PointZ@u4 PointZ@d1 PointZ@a1 PointZ@w10 PointZ@b4 ASTEROIDRe@b4 PointZ@b4,d1,a1"
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; arms=$3; shift 3
    wait_run() { until "$@"; [ $? != 8 ]; do sleep 45; done; }
    for job in "$@"; do i=${job%%:*}; s=${job##*:}
      wait_run "$here/job.sh" "$g" "$i" "$s" $arms
      wait_run "$here/py_gpu.sh" "$g" own_err.py "$i" "$s" PointZ@u4 PointZ@d1 PointZ@a1 PointZ@w10 PointZ@b4 PointZ@b4,d1,a1
    done; echo "worker $g done"' _ "$here" "$g" "$arms" ${q[$g]} > "$work/out/logs/auto3_$g.log" 2>&1 < /dev/null &
done
echo queued
