#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>>"$res/checks/E69-finish.lock"
flock -n 7 || exit 8
out="$res/reports/E69"
timeout 10800 "$PY" -Bu "$p/e69_stream.py" >"$res/logs/E69-wandb.log" 2>&1 &
stream=$!
for i in {1..1080}; do
  count=$(find "$res/raw" -name 'E69-*.npz' |wc -l)
  [[ $count == 60 ]] && break
  echo "$(date -Is) $count/60"
  sleep 10
done
test "$count" == 60
"$PY" -Bu "$p/e69_report.py"
{
 echo 'Independently check E69 adjudication, safety, transfer and caveats in English (<200 words). No tools. Use the supplied evidence only.'
 cat "$out/registered.md" "$repo/research/protocols/20261219_p1_checks.md"
 sed '/In W&B select DP/,$d' "$out/draft.md"
 cat "$p/e69_specs.py" "$p/e69_train.py"
} | timeout 150 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E69-review.md" 2>"$res/checks/E69-review.err" &
review=$!
for i in {1..12};do
  kill -0 "$stream" 2>/dev/null || break
  sleep 5
done
if ! kill -0 "$stream" 2>/dev/null && ! wait "$stream"; then
  timeout 100 "$PY" -Bu "$p/e69_stream.py" || echo 'W&B unavailable'
fi
wait "$review" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" E69 E69
