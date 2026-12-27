#!/bin/bash
# 2026-12-26: the public ASTEROID code, unmodified, with its own configs: ASTEROID and DPT on navigation-episodic and
# darkroom-easy, seeds 42-44. Each GPU worker starts after the install finished and its cycle-4 worker is done.
# GPU 3 is never used.
here=$(cd "$(dirname "$0")" && pwd)
export work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}  # venv, ASTEROID clone, checkpoints and logs stay outside Git
gpus=(4 5 6 7 0 1 2); n=0; declare -A q
for cfg in navigation-episodic darkroom-easy; do for s in 42 43 44; do for m in asteroid dpt; do g=${gpus[$((n % 7))]}; q[$g]+="$m:$cfg:$s "; n=$((n+1)); done; done; done
for g in ${ONLY:-${gpus[@]}}; do
  nohup setsid bash -c 'here=$1; g=$2; shift 2
    until grep -q INSTALL_OK "$work/orig/install.log" && grep -q "^worker $g done" "$work/out/logs/auto4_$g.log"; do sleep 60; done
    for job in "$@"; do IFS=: read m cfg s <<< "$job"; until "$work/orig_job.sh" "$g" "$m" "$cfg" "$s"; [ $? != 8 ]; do sleep 60; done; done
    echo "worker $g done"' _ "$here" "$g" ${q[$g]} > "$work/out/logs/orig1${ONLY:+b}_$g.log" 2>&1 < /dev/null &
done
echo queued
