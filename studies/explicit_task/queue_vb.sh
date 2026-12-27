#!/bin/bash
# VariBAD-style arm on all 8 tasks x 3 seeds. Each worker waits until the first batch's worker on its GPU has finished,
# then runs its jobs in sequence. job.sh refuses a GPU that has any compute process.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 190 189 177 191 194 179 178 192; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2; until grep -q "^worker" "$work/out/logs/gpu$g.log"; do sleep 30; done
    for job in "$@"; do until "$here/job.sh" "$g" "${job%%:*}" "${job##*:}" VariBADOwn; [ $? != 8 ]; do sleep 60; done; done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/vb$g.log" 2>&1 < /dev/null &
done
echo queued
