#!/bin/bash
source "$(dirname "$0")/env.sh"
export COUNT_ID=159
d=$res/reports/E159
while true; do
  if grep -qvx '0' "$res"/logs/E159-*.rc 2>/dev/null; then echo 'check job'; exit 2; fi
  if grep -q 'Traceback' "$res"/logs/E159-{metrics,fit_stream}-*; then echo 'check streams'; exit 3; fi
  n=$(find "$res/raw" -name 'E159-*.sha'|wc -l)
  echo "$(date -Is) $n/222"
  if [[ "$n" -eq 222 && -s "$d/s42/entries.json" && -s "$d/s43/entries.json" && -s "$d/s44/entries.json" ]];then break; fi
  sleep 25
done
for t in audit report secondary reuse validity; do
  if [[ "$t" == audit ]]; then "$PY" "$p/count_audit.py" 42 43 44; else "$PY" "$p/count_$t.py"; fi
done
bash "$p/count_review.sh"
