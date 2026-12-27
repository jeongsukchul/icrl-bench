#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1; shift
for spec in "$@"; do
  id=$COUNT_ID; seed=$spec
  job=E$id-$seed
  [[ "$id" =~ ^(158|159)$ && "$seed" =~ ^(4[23456789]|50)$ ]]
  log="$res/logs/$job-budget-$(date +%s)"
  "$PY" tools/check_research_queue.py >"$log.queue" || exit 8
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name --format=csv >"$log.owners"
  (
     exec 6>>"$HOME/.icrl-$uuid.lock"
     flock -n 6 || exit 8
     export ICRL_FORK_ID=153
     script=count_run.py
     bash "$p/device.sh" "$gpu" "$job" "$script" "$id"
  ) > "$log.log" 2>&1 && rc=0 || rc=$?
  echo "$rc" >"$log.rc"
  echo "$job $rc $(date -Is)"
  [[ "$rc" -eq 0 ]] || exit "$rc"
done
