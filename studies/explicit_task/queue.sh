#!/bin/bash
# Run the whole own-rollout batch: 8 tasks x 3 seeds x 5 arms, one worker per GPU, jobs in sequence on each GPU.
# GPU 3 is left alone (reserved by the benchmark's own notes). A worker stops if its GPU is taken by someone else.
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$work/out/logs"
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(0 1 2 4 5 6 7); n=0; declare -A q
for i in 190 189 177 191 194 179 178 192; do for s in 42 43 44; do g=${gpus[$((n % 7))]}; q[$g]+="$i:$s "; n=$((n+1)); done; done
for g in "${gpus[@]}"; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2; for job in "$@"; do "$here/job.sh" "$g" "${job%%:*}" "${job##*:}" ASTEROIDRe FMOwn PointOwn GaussianOwn GMM4Own; rc=$?; [ $rc = 8 ] && { echo "stopped: GPU $g busy before $job"; break; }; done; echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/gpu$g.log" 2>&1 < /dev/null &
done
echo started
