#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 7>>"$res/checks/E68-finish.lock"
flock -n 7 || exit 8
out="$res/reports/E68"
timeout 5400 "$PY" -Bu "$p/e68_stream.py" >"$res/logs/E68-wandb.log" 2>&1 &
stream=$!
for i in {1..540}; do
  count=$(find "$res/raw" -name 'E68-*.npz' |wc -l)
  [[ $count == 24 ]] && break
  echo "$(date -Is) $count/24"
  for rc in "$res"/logs/E68-*-a1.rc;do
    if [[ -f "$rc" && $(cat "$rc") != 0 ]];then
      echo "check worker $rc" 
      exit 1
    fi
  done
  sleep 10
done
test "$count" == 24
"$PY" -Bu "$p/e68_report.py"
{
 echo 'Independently check E68 adjudication, safety, transfer and caveats in English (<200 words). No tools. Use the supplied evidence only.'
 cat "$out/registered.md" "$repo/research/protocols/20261219_temporal_noise_audit.md"
 sed '/In W&B select family/,$d' "$out/draft.md"
 cat "$p/e68_specs.py" "$p/e68_eval.py"
} | timeout 150 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E68-review.md" 2>"$res/checks/E68-review.err" &
review=$!
for i in {1..12};do
  kill -0 "$stream" 2>/dev/null || break
  sleep 5
done
if ! kill -0 "$stream" 2>/dev/null && ! wait "$stream"; then
  timeout 100 "$PY" -Bu "$p/e68_stream.py" || echo 'W&B unavailable'
fi
wait "$review" || echo 'Fable unavailable'
"$PY" -Bu "$p/finalize.py" E68 E68
