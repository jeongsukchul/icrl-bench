#!/bin/bash
source "$(dirname "$0")/env.sh"
d="$res/reports/E144"
exec 5>>"$res/logs/E144-completion.lock"
flock -n 5 || exit 8
[[ $(find "$res/raw" -name 'E144-*.npz'|wc -l) == 84 ]]
"$PY" -Bu "$p/exclusion_report.py"
for part in 0 1 2 3; do
    timeout 300 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records(144)[$part::4])" > "$res/logs/E144-stream-$part.log" 2>&1 &
done
{
    echo 'Check verdict independently. Identify errors or strongest counterclaim, 160 words. No tools. Data only. x starts at 0. E141 also uses same E93 controller.'
    cat "$d/registered.md" "$p/route_evidence.py"
    sed -n '130,139p;192,203p' "$p/prefix_world.py"
    head -n 119 "$d/draft.md"
} | timeout 145 claude -p --model fable --effort high --tools "" >"$res/checks/E144-review.md" 2>"$res/checks/E144-review.err" || echo 'Fable unavailable'
wait
