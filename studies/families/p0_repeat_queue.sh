#!/bin/bash
source "$(dirname "$0")/env.sh"
export ICRL_P0_REPLICATION=1
gpu=$1; shift
for spec in "$@"; do
  IFS=: read -r id seed <<< "$spec"
  job=E$id-$seed
  [[ "$id" =~ ^148$ && "$seed" =~ ^(4[56789]|50)$ ]]
  log="$res/logs/$job-p0-$(date +%s)"
  "$PY" tools/check_research_queue.py >"$log.queue" || exit 8
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name --format=csv >"$log.owners"
  (
     exec 6>>"$HOME/.icrl-$uuid.lock"
     flock -n 6 || exit 8
     script=p0_repeat.py
     bash "$p/device.sh" "$gpu" "$job" "$script" "$id"
  ) > "$log.log" 2>&1 && rc=0 || rc=$?
  echo "$rc" >"$log.rc"
  echo "$job $rc $(date -Is)"
  [[ "$rc" -eq 0 ]] || exit "$rc"
done
