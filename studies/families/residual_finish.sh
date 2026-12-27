#!/bin/bash
source "$(dirname "$0")/env.sh"
i=$1
case $i in 128) count=72; fn=ablation;;129) count=168; fn=policy;;*) exit 2;;esac
exec 5>>"$res/logs/E$i-completion.lock"
flock -n 5 || exit 8
for ((k=0;k<1500;k++)); do
  if [[ $(find "$res/raw" -name "E$i-*.npz" |wc -l) -eq $count ]]; then break; fi
  if grep -Hvx 0 "$res/logs/E$i"-[0-9]*.rc 2>/dev/null;then echo "incomplete process detected";exit 2;fi
  sleep 5
done
"$PY" -Bu -c "from residual_report import $fn;$fn()"
bash "$p/residual_publish.sh" "$i" &
upload=$!
timeout 140 bash "$p/residual_review.sh" "$i" || echo 'review unavailable'
wait "$upload" || echo 'W&B incomplete'
"$PY" -Bu "$p/finalize.py" "E$i" "E$i"
