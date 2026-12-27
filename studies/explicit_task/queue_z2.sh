#!/bin/bash
# History-blind policy arms (policy reads observation and z only) on the other 5 tasks x 3 seeds.
# job.sh refuses a GPU that has any compute process; a worker waits and retries.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 177 194 179 178 192; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    for job in "$@"; do until "$here/job.sh" "$g" "${job%%:*}" "${job##*:}" PointZ GaussianZ FMZ VariBADZ GMM4Z; [ $? != 8 ]; do sleep 60; done; done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/zb$g.log" 2>&1 < /dev/null &
done
echo queued
