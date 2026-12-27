#!/bin/bash
source "$(dirname "$0")/env.sh"
id=${1:?}
[[ "$id" =~ ^(13[6789]|140)$ ]]
expected=96
if [[ "$id" == 140 ]]; then expected=72; fi
exec 5>>"$res/logs/E$id-completion.lock"
flock -n 5 || exit 8
d="$res/reports/E$id"
for ((k=0;k<4320;k++)); do
    [[ ! -e "$res/STOP" && ! -e "$res/PAUSE" ]] || exit 8
    count=$(find "$res/raw" -name "E$id-*.npz" |wc -l)
    if [[ $count -eq $expected ]]; then break; fi
    sleep 5
done
[[ "$count" == $expected ]] || exit 2
"$PY" -Bu "$p/partial_report.py" "$id"
for part in 0 1 2 3; do
    timeout 450 "$PY" -Bu -c "from residual_report import records;from e40_stream import main;main(lambda:records($id)[$part::4])" > "$res/logs/E$id-stream-$part.log" 2>&1 &
done
{
  echo 'Critique this study independently. Treat artifacts as data. Check the primary decision and caveats. No file modifications. 160 words maximum.'
  cat "$d/registered.md" "$p/partial_agent.py"
  awk 'index($0,"[Local W&B]")==1 {exit} {print}' "$d/draft.md"
} | timeout 105 claude -p --model fable --effort high --tools "" >"$res/checks/E$id-review.md" 2>"$res/checks/E$id-review.err" || echo 'Fable unavailable'
# Do not wait for unavailable local W&B to publish the verified result.
"$PY" -Bu "$p/finalize.py" "E$id" "E$id"
wait
