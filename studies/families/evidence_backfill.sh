#!/bin/bash
# A queued last seed can start on a device freed by Reacher. device.sh owns
# the same experiment/seed lock as the initial queue, so work cannot overlap.
source "$(dirname "$0")/env.sh"
gpu=$1; prev=$2; target=$3
for ((n=0;n<360;n++)); do
 [[ ! -e "$res/STOP" && ! -e "$res/PAUSE" ]] || exit 8
 if grep -q "^E$prev-44 0 " "$res/logs/$4"; then
   [[ ! -f "$res/raw/E$target-44-DPTFull-ID.npz" ]] || exit 0
   sleep 4
   exec bash "$p/evidence_queue.sh" "$gpu" "$target:44"
 fi
 sleep 10
done
