#!/bin/bash
source "$(dirname "$0")/env.sh"
for s in 42 43 44;do
  for try in {1..90};do
    rc=0
    bash "$p/device.sh" 7 "E29-$((100+s))" e29_fit.py || rc=$?
    if [[ $rc != 8 ]];then break;fi
    [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
    sleep 30
  done
  if [[ $rc != 0 ]];then echo "fit failure for $s exit $rc";fi
done
