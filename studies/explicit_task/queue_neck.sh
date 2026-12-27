#!/bin/bash
# Shared-trunk arms on 3 tasks x 3 seeds. Each worker starts after the combined-arm worker on its GPU has finished,
# and waits while the GPU has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 7 4 5 6); n=0; declare -A q
for i in 189 190 191; do for s in 42 43 44; do g=${gpus[$((n % 5))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2; until grep -q "^worker" "$work/out/logs/vbz$g.log"; do sleep 30; done
    for job in "$@"; do until "$here/job.sh" "$g" "${job%%:*}" "${job##*:}" JointZPoint JointZFM JointBPoint JointBFM; [ $? != 8 ]; do sleep 45; done; done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/neck$g.log" 2>&1 < /dev/null &
done
echo queued
