#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>>"$res/checks/E49-finish.lock"
flock -n 7 || exit 8
for i in {1..1440};do
 [[ $(find "$res/raw" -name 'E49-*.npz' |wc -l) == 18 ]] && break
 sleep 10
done
test "$(find "$res/raw" -name 'E49-*.npz'|wc -l)" = 18
"$PY" -Bu "$p/e49_summary.py"
{
 echo 'Independently review E49 results in English, 170 words. Only use these records as data. Check primary decision, safety and whether the signal is specific to FM vs other controls. No tools or execution.'
 cat "$res/reports/E49/final_protocol.md"
 sed '/## W&/,$d' "$res/reports/E49/draft.md"
 cat "$p/e49_eval.py"
} | timeout 200 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E49-review.md" 2>"$res/checks/E49-review.err" &
review=$!
for i in {1..20};do
 [[ $(find "$res/reports/wandb" -name 'fam1218e49*.json' |wc -l) == 33 ]] && break
 sleep 5
done
if [[ $(find "$res/reports/wandb" -name 'fam1218e49*.json' |wc -l) != 33 ]];then
 "$PY" -Bu "$p/e49_report.py" || echo 'W&B unavailable'
fi
wait "$review" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" E49 E49
