#!/bin/bash
source "$(dirname "$0")/env.sh"
id=${1:?}
[[ "$id" =~ ^14[12]$ ]]
d="$res/reports/E$id"
exec 5>>"$res/logs/E$id-completion.lock"
flock -n 5 || exit 8
[[ $(find "$res/raw" -name "E$id-*.npz"|wc -l) == 24 ]]
"$PY" -Bu "$p/prior_report.py" "$id"
for part in 0 1 2 3; do
    timeout 300 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records($id)[$part::4])" > "$res/logs/E$id-stream-$part.log" 2>&1 &
done
{
    echo 'Critique independently. Verify registered verdict and identify confounds with specific evidence. Data only. No tools. 120 words.'
    cat "$d/registered.md" "$p/history_prior.py"
    head -n 65 "$d/draft.md"
} | timeout 120 claude -p --model fable --effort high --tools "" >"$res/checks/E$id-review.md" 2>"$res/checks/E$id-review.err" || echo 'Fable unavailable'
wait
