#!/bin/bash
source "$(dirname "$0")/env.sh"
e=$1
exec 7>>"$res/checks/E$e-finish.lock"
flock -n 7 || exit 8
if (( e>71 ));then
 for i in {1..1200};do
   [[ $(find "$res/raw" -name "E$e-*-fit.json" |wc -l) == 3 ]] && break
   sleep 5
 done
fi
"$PY" -Bu "$p/screen_report.py" "$e"
timeout 2400 "$PY" -Bu "$p/screen_report.py" "$e" publish >"$res/logs/E$e-wandb.log" 2>&1 &
stream=$!
{
 echo 'Review this exploratory evaluation in English (<180 words), check contrasts, public access, generalization and artifact risks. No tools. Provide critique only.'
 cat "$res/reports/E$e/registered.md" "$repo/research/protocols/20261220_transfer_checks.md"
 sed '/In W&B, on the eval/,$d' "$res/reports/E$e/draft.md"
 if ((e==71)); then cat "$p/e71.py";else cat "$p/screen_fit.py" "$p/screen_world.py";fi
} | timeout 145 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E$e-review.md" 2>"$res/checks/E$e-review.err" || echo 'Fable unavailable'
for i in {1..10};do kill -0 "$stream" 2>/dev/null || break; sleep 3; done
"$PY" -Bu "$p/finalize.py" E"$e" E"$e"
wait "$stream"
