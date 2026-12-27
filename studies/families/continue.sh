#!/bin/bash
source "$(dirname "$0")/env.sh"
gpu=$1; wait_for=$2; exp=$3; seed=$4
f="$res/logs/$wait_for.rc"
while [[ ! -f "$f" && ! -f "$res/STOP" ]]; do sleep 10; done
[[ -f "$f" && $(cat "$f") == 0 ]] || exit 7
[[ ! -f "$res/raw/$exp-$seed-OOD.npz" ]] || exit 0
for trial in {1..90}; do
  [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
  rc=0; bash "$p/device.sh" "$gpu" "$exp-$seed" paired.py "$exp" || rc=$?
  [[ $rc == 8 ]] || exit "$rc"
  sleep 40
done
exit 8
