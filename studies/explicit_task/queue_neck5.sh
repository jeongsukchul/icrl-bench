#!/bin/bash
# 2026-12-25: bottleneck (JointB) arms on the 5 remaining tasks x 3 seeds, then the z=0 control for JointB on all 8 tasks.
# GPU 3 is never used. job.sh / zero_gpu.sh exit 8 when the GPU has a compute process; the worker then waits.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 177 194 178 179 192; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="T$i:$s "; n=$((n+1)); done; done
for i in 189 190 191; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="Z$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    for job in "$@"; do k=${job:0:1}; j=${job:1}; i=${j%%:*}; s=${j##*:}
      if [ $k = T ]; then until "$here/job.sh" "$g" "$i" "$s" JointBPoint JointBFM; [ $? != 8 ]; do sleep 45; done; fi
      until "$here/zero_gpu.sh" "$g" "$i" "$s" JointBPoint JointBFM; [ ${PIPESTATUS[0]:-0} != 8 ] && ! tail -1 "$work/out/logs/neck5_$g.log" | grep -q "is in use"; do sleep 45; done
    done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/neck5_$g.log" 2>&1 < /dev/null &
done
echo queued
