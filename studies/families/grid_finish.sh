#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
case "$e" in E53) bundles=72; runs=96;; E54) bundles=12; runs=102;; *) exit 1;; esac
exec 7>>"$res/checks/$e-finish.lock"
flock -n 7 || exit 8
count(){ find "$res/raw" -name "$e-*.npz"|wc -l; }
receipts(){ find "$res/reports/wandb" -name "fam1218${e,,}*.json" |wc -l; }
for i in {1..1080};do
 [[ $(count) == "$bundles" ]] && break
 sleep 10
done
test "$(count)" = "$bundles"
"$PY" -Bu "$p/grid_summary.py" "$e"
{
 echo 'Independently review in English under 200 words. Evidence only, no tool calls. Check the preregistered rule, exact numbers, main limitations of reuse and extension. Do not propose new runs.'
 cat "$res/reports/$e/registered.md"
 sed '/In local W\&B/,$d' "$res/reports/$e/draft.md"
 cat "$p/${e,,}_eval.py"
 head -22 "$p/grid_summary.py"
} | timeout 200 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/$e-review.md" 2>"$res/checks/$e-review.err" &
review=$!
for i in {1..24}; do
 [[ $(receipts) == "$runs" ]] && break
 sleep 5
done
if [[ $(receipts) != "$runs" ]];then
 timeout 180 "$PY" -Bu "$p/grid_report.py" "$e" || echo 'W&B unavailable'
fi
wait "$review" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" "$e" "$e"
