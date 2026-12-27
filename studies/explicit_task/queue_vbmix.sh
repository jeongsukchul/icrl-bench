#!/bin/bash
# Estimator + VariBAD-style learned code, on 3 tasks x 3 seeds. A worker waits while its GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(5 6 1 2 4); n=0; declare -A q
for i in 189 190 191; do for s in 42 43 44; do g=${gpus[$((n % 5))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    for job in "$@"; do until "$here/job.sh" "$g" "${job%%:*}" "${job##*:}" FMVBOwn GMM4VBOwn PointVBOwn FMVBZ GMM4VBZ PointVBZ; [ $? != 8 ]; do sleep 45; done; done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/mix$g.log" 2>&1 < /dev/null &
done
echo queued
