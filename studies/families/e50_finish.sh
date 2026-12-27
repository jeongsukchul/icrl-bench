#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>>"$res/checks/E50-finish.lock"
flock -n 7 || exit 8
for i in {1..1440};do
 [[ $(find "$res/raw" -name 'E50-*.npz' |wc -l) == 36 ]] && break
 sleep 10
done
test "$(find "$res/raw" -name 'E50-*.npz'|wc -l)" = 36
"$PY" -Bu "$p/e50_summary.py"
{
 echo 'Independently review E50 in English under 200 words. Evidence only, no tool calls. Check preregistered rule vs numbers, what can and cannot transfer. Do not propose new runs.'
 cat "$res/reports/E50/registered.md"
 sed '/In local W\&B/,$d' "$res/reports/E50/draft.md"
 head -60 "$p/e50_eval.py"
} | timeout 200 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E50-review.md" 2>"$res/checks/E50-review.err" &
review=$!
for i in {1..20};do
 [[ $(find "$res/reports/wandb" -name 'fam1218e50*.json' |wc -l) == 66 ]] && break
 sleep 5
done
if [[ $(find "$res/reports/wandb" -name 'fam1218e50*.json' |wc -l) != 66 ]];then
 timeout 180 "$PY" -Bu "$p/e50_report.py" || echo 'W&B unavailable'
fi
wait "$review" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" E50 E50
