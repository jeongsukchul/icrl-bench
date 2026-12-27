#!/bin/bash
source "$(dirname "$0")/env.sh"
id=${1:?}
case "$id" in 127|128|129) offset=0;; *) exit 2;; esac
for spec in ${SPECS:-0:81:42 1:81:43 2:81:44 4:80:42 5:80:43 6:80:44}; do
  IFS=: read -r gpu task seed <<< "$spec"
  job=E${id}-$((offset+seed+100*(task-80)))
  log="$res/logs/$job-$(date +%s)"
  (
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    exec 6>>"$HOME/.icrl-$uuid.lock"
    flock -n 6 || exit 8
    bash "$p/device.sh" "$gpu" "$job" "residual_${id}.py" "$task"
  ) >"$log.log" 2>&1 &
  echo "$!" > "$log.pid"
  echo "$! $log" 
done
for jobpid in $(jobs -p); do
  if wait "$jobpid"; then rc=0; else rc=$?; fi
  for f in "$res"/logs/E${id}-*.pid; do if [[ $(cat "$f") == "$jobpid" ]]; then echo "$rc" > "${f%.pid}.rc"; fi; done
done
