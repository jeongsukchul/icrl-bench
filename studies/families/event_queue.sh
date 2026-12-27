#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1; script=$2; shift 2; [[ "$script" =~ ^event_(world|run)$ ]]
for spec in "$@"; do
  IFS=: read -r id seed <<< "$spec"
  job=E$id-$seed
  [[ "$id" =~ ^(162|163)$ && "$seed" =~ ^4[234]$ ]]
  log="$res/logs/$job-event-$script-$(date +%s)"
  "$PY" tools/check_research_queue.py >"$log.queue" || cat "$log.queue"
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name --format=csv >"$log.owners"
  (
     exec 6>>"$HOME/.icrl-$uuid.lock"
     flock -n 6 || exit 8
     bash "$p/device.sh" "$gpu" "$job" "$script.py" "$id"
  ) > "$log.log" 2>&1 && rc=0 || rc=$?
  echo "$rc" >"$log.rc"
  echo "$job $rc $(date -Is)"
  [[ "$rc" -eq 0 ]] || exit "$rc"
done
