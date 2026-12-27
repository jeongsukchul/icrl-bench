#!/bin/bash
source "$(dirname "$0")/env.sh"
for spec in 0:81:42 1:81:43 2:81:44 4:80:42 5:80:43 6:80:44; do
 (
  IFS=: read -r gpu task seed <<< "$spec"
  job=E124-$((seed+100*(task-80)))
  rc=$(ls -t "$res"/logs/"$job"-*.pid |head -1)
  rc="${rc%.pid}.rc"
  for i in $(seq 1 400); do
   if [[ -e "$rc" ]]; then
    if [[ $(cat "$rc") != 0 ]]; then echo "fit failed $spec"; exit 1; fi
    if [[ "$task" == 81 || -e "$res/reports/E124/${seed}_OOD_ASTEROIDFull.npz" ]]; then
     SPECS="$spec" bash "$p/context_launch.sh" probe
     exit 0
    fi
   fi
   sleep 4
  done
  echo "timeout $spec"
 ) &
done
wait
