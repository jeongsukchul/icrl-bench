#!/bin/bash
# 2026-12-26 cycle 4: scale data and updates together (b4,u4 and b8,u8) for PointZ and the history-policy control,
# then estimator error and the true-code control at the larger budget. Room40 runs b4,u4 only (memory).
# GPU 3 is never used. Workers wait while their GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 192 189 179; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    wait_run() { until "$@"; [ $? != 8 ]; do sleep 45; done; }
    for job in "$@"; do i=${job%%:*}; s=${job##*:}
      arms="PointZ@b4,u4 ASTEROIDRe@b4,u4"; pz="PointZ@b4,u4"
      if [ $i != 192 ]; then arms="$arms PointZ@b8,u8 ASTEROIDRe@b8,u8"; pz="$pz PointZ@b8,u8"; fi
      wait_run "$here/job.sh" "$g" "$i" "$s" $arms
      wait_run "$here/py_gpu.sh" "$g" own_err.py "$i" "$s" $pz
      wait_run "$here/py_gpu.sh" "$g" own_oracle.py "$i" "$s" $pz PointZ@b4
    done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/auto4_$g.log" 2>&1 < /dev/null &
done
echo queued
