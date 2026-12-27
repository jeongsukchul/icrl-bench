#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gpu=$1; shift
exec 9>>"logs/probe-$gpu.guard"
flock -n 9 || exit 32
for i in {1..240};do
  [[ ! -e STOP ]] || exit 0
  if [[ -f logs/e07_$gpu.rc ]];then
    [[ $(cat logs/e07_$gpu.rc) == 0 ]] || exit 1
    rc=0
    bash device.sh "$gpu" probe.py "$@" >>"logs/probe-$gpu.log" 2>&1 || rc=$?
    if (( rc != 32 ));then echo "$rc" >"logs/probe-$gpu.rc";exit "$rc";fi
  fi
  sleep 15
done
exit 32
