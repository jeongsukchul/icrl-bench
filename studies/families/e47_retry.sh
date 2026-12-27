#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
P=studies/families
B=runs/track_a_1215/families_1218
for job in 0-BC 1-Multi 2-Original 4-Local 5-Single 6-Cost; do
 (
 arm=${job#*-}
 for t in {1..80};do
   if grep -q 'Incompatible shapes for broadcasting' "$B/checks/E47-$arm.log";then
     sleep 3
     for attempt in {1..5};do
      rc=0
      bash "$P/e47_device.sh" "${job%-*}" "$arm" >"$B/checks/E47-v2-$arm.log" 2>&1 || rc=$?
      if [[ $rc != 32 ]];then exit "$rc";fi
      sleep 4
     done
     exit 32
   fi
   sleep 2
 done
 ) &
done
wait
