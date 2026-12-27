#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1
shift
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 6>>"$HOME/.icrl-$uuid.lock"
flock -n 6 || exit 8
for task in "$@"; do
 IFS=: read -r e seed methods <<<"$task"
 [[ $e =~ ^E(5[5-9]|6[012])$ && $seed =~ ^4[234]$ ]] || exit 9
 exec 5>>"$res/logs/$e-$seed.worker.lock"
 flock -n 5 || exit 8
 if bash "$p/device.sh" "$gpu" "$e-$seed" belief_train.py "$e" ${methods//,/ }; then
    echo "done $task"
 else
    rc=$?
    echo "ERROR $task $rc"
    exit "$rc"
 fi
 exec 5>&-
done
