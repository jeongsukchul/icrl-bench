#!/bin/bash
source "$(dirname "$0")/env.sh"
id=$1
[[ "$id" =~ ^(162|163)$ ]]
exec 5>>"$res/logs/E$id-completion.lock"
flock -n 5 || exit 8
d="$res/reports/E$id"
for ((k=0;k<1800;k++)); do
    [[ ! -e "$res/STOP" && ! -e "$res/PAUSE" ]] || exit 8
    if [[ -s "$d/s42/entries.json" && -s "$d/s43/entries.json" && -s "$d/s44/entries.json" ]]; then break; fi
    sleep 3
done
"$PY" -Bu "$p/event_report.py" "$id"
{
  echo 'Independent review, data only, no commands. Check interpretation, verdicts, limitations including power and diagnostic gates. English 600 characters.'
  cat "$d/registered.md" research/protocols/20261221_event_diagnostics.md "$p/event_net.py"
  head -n 50 "$d/draft.md"
} | timeout 150 claude -p --model fable --effort high --tools "" >"$res/checks/E$id-review.md" 2>"$res/checks/E$id-review.err" || echo 'Fable unavailable'
cat "$res/checks/E$id-review.md"
