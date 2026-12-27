#!/bin/bash
source "$(dirname "$0")/env.sh"
s=$1
train=$2
[[ $s =~ ^4[234]$ && $train == "$res/logs/train-E31-$s-"*.rc ]]
while [[ ! -s $train ]];do
 [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
 (( SECONDS < 7200 )) || { echo "Missing $train"; exit 2; }
 sleep 6
done
[[ $(cat "$train") == 0 ]] || { echo "Training exited nonzero $train"; exit 1; }
for i in {1..20};do
 [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
 if bash "$p/device.sh" "$((s-38))" "E31-$s" e31_probe.py;then exit 0;else rc=$?;fi
 [[ $rc == 8 ]] || exit "$rc"
 sleep 15
done
exit 8
