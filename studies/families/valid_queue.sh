#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
block=$2
[[ "$block" =~ ^[0-3]$ ]]
export COUNT_ID=159 ICRL_FORK_ID=153
job=E160-$block
log=$res/logs/$job-valid-$(date +%s)
"$PY" tools/check_research_queue.py >"$log.queue"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
nvidia-smi -i "$uuid" --query-compute-apps=pid,process_name --format=csv >"$log.owners"
exec 6>>"$HOME/.icrl-$uuid.lock"; flock -n 6 || exit 8
bash "$p/device.sh" "$gpu" "$job" valid_run.py >"$log.log" 2>&1 && rc=0 || rc=$?
echo "$rc" > "$log.rc"; echo "$job $rc"; exit "$rc"
