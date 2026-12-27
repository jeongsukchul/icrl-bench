#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 9>>"$res/checks/E115-finish.lock"
flock -n 9 || exit 8
test -n "${CODEX_THREAD_ID:-}"
exec >>"$res/logs/E115-watch.log" 2>&1
cd "$p"
echo "start $(date)"
while [[ $(find "$res/raw" -name 'E115-*.npz' | wc -l) -lt 42 ]]; do
  timeout 145 "$PY" -Bu control_checks_report.py 115 upload || echo "Pending uploads"
  sleep 45
done
"$PY" -Bu control_checks_report.py 115
{
 echo 'Independent critique, English <180 words, no tools. Assess E115 against its original threshold, distinguish upper bound, assistance and action learning, confounds. Data follows.'
 sed -n '/## E115/,$p' "$res/reports/E115/registered.md"
 sed '/Local W\&B/,$d' "$res/reports/E115/draft.md"
 grep '^-[ ]OOD' "$res/reports/E115/paired.md"|head -8
 head -90 push_intervene.py
} | timeout 140 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/E115-review.md" 2>"$res/checks/E115-review.err" || echo 'review unavailable'
timeout 150 "$PY" -Bu control_checks_report.py 115 upload || echo 'Pending uploads'
"$PY" -Bu finalize.py E115 E115
echo "done $(date)"
