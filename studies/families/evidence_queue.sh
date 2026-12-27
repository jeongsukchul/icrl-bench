#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1; shift
for spec in "$@"; do
 IFS=: read -r id seed <<< "$spec"
 [[ "$id" =~ ^(16[5-9]|17[012])$ && "$seed" =~ ^4[234]$ ]]
 job=E$id-$seed
 log="$res/logs/$job-evidence-$(date +%s)"
 "$PY" tools/check_research_queue.py >"$log.queue" || cat "$log.queue"
 uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
 nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name --format=csv >"$log.owners"
 (
  exec 6>>"$HOME/.icrl-$uuid.lock"
  flock -n 6 || exit 8
  bash "$p/device.sh" "$gpu" "$job" evidence_run.py "$id"
 ) > "$log.log" 2>&1 && rc=0 || rc=$?
 echo "$rc" > "$log.rc"
 echo "$job $rc $(date -Is)"
 [[ "$rc" -eq 0 ]] || exit "$rc"
done
