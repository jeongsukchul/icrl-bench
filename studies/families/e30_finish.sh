#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>> "$res/logs/E30-finish.lock"
flock -n 7 || exit 8
until_file(){
 while [[ ! -s "$1" ]];do
  [[ ! -f "$res/STOP" && ! -f "$res/PAUSE" && $SECONDS -lt 19200 ]] || exit 8
  sleep 10
 done
}
for s in 42 43 44;do until_file "$res/reports/E30/context-done-$s.json";done
"$PY" -Bu "$p/e30_report.py" diag
for s in 42 43 44;do
 for g in Z Raw Bridge;do
  for split in ID OOD;do until_file "$res/pieces/E30-$g-$s-$split.npz";done
 done
done
latest=$(ls -1t "$res"/logs/verify-E30-*.log |head -1)
until_file "${latest%.log}.rc"
[[ $(cat "${latest%.log}.rc") = 0 ]] || exit 3
"$PY" -Bu "$p/e30_report.py" merge
bash "$p/finish.sh" E30
