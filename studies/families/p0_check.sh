#!/bin/bash
source "$(dirname "$0")/env.sh"
id=$1
[[ $id =~ ^14[567]$ ]]
d="$res/reports/E$id"
exec 5>>"$res/logs/E$id-completion.lock"
flock -n 5 || exit 8
"$PY" -Bu "$p/p0_report.py" "$id"
for part in 0 1 2 3; do
    timeout 320 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records($id)[$part::4])" > "$res/logs/E$id-stream-$part.log" 2>&1 &
done
{
    echo 'Independently verify registered decision, strongest limitation. 80 words. No tools. Source excerpts below.'
    head -10 "$d/draft.md"
    if [[ $id == 145 ]]; then
        sed -n '33,69p' "$p/p0_probe.py"
        grep 'FM|' "$d/draft.md"|head -16
    else
        sed -n '17,74p' "$p/p0_route.py"
        grep -E '^\|(ID|OOD)\|.*(−|Mean)' "$d/draft.md" |head -22
    fi
} | timeout 125 claude -p --model fable --effort high --tools "" >"$res/checks/E$id-review.md" 2>"$res/checks/E$id-review.err" || echo 'Fable unavailable'
wait
