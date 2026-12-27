#!/bin/bash
source "$(dirname "$0")/env.sh"
phase=${1:?}
case "$phase" in bank|run) ;; *) exit 2;; esac
for spec in ${SPECS:-0:131:42 1:131:43 2:131:44 4:130:42 5:130:43 6:130:44}; do
  IFS=: read -r gpu id seed <<< "$spec"
  job=E$id-$seed
  log="$res/logs/$job-$phase-$(date +%s)"
  (
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    exec 6>>"$HOME/.icrl-$uuid.lock"
    flock -n 6 || exit 8
    bash "$p/device.sh" "$gpu" "$job" "outcome_$phase.py" "$id"
  ) >"$log.log" 2>&1 &
  echo "$!" > "$log.pid"
  echo "$! $log"
done
for jobpid in $(jobs -p); do
  if wait "$jobpid"; then rc=0; else rc=$?; fi
  for f in "$res"/logs/E13[01]-*-"$phase"-*.pid; do if [[ $(cat "$f") == "$jobpid" ]]; then echo "$rc" > "${f%.pid}.rc"; fi; done
done
