#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
case $e in
  E24) seeds="42 43 44 45 46";;
  *) seeds="42 43 44";;
esac
for seed in $seeds; do
  for sp in ID OOD;do
    while [[ ! -s "$res/raw/$e-$seed-$sp.npz" ]];do
      [[ ! -f "$res/STOP" ]] || exit 8
      sleep 15
    done
  done
done
"$PY" -Bu "$p/results.py" "$e"
bash "$p/review.sh" "$e" "$e" &
review=$!
for trial in 1 2 3;do
  if bash "$p/upload.sh" "$e";then break;fi
  sleep 20
done
wait "$review" || echo "Review unavailable $e"
"$PY" -Bu "$p/finalize.py" "$e" "$e"
