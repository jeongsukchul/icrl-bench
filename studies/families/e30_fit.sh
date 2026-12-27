#!/bin/bash
source "$(dirname "$0")/env.sh"
for s in 42 43 44;do
 for try in {1..90};do
   rc=0
   bash "$p/device.sh" 7 "E30-$((100+s))" e30_train.py fit || rc=$?
   [[ $rc == 8 ]] || break
   [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" ]] || exit 8
   sleep 30
 done
 if [[ $rc != 0 ]];then echo "failed $s rc=$rc"; fi
done
