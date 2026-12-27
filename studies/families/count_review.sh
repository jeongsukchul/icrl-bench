#!/bin/bash
source "$(dirname "$0")/env.sh"
d=$res/reports/E$COUNT_ID
{
 echo 'Provide independent English results review <=170 words. Assess original criteria, safety, seed dependence, FM vs Gaussian and selection vs N1, no tools or action. Do not assume interchangeability.'
 cat "$d/registered.md" "$d/preflight.md"
 head -32 "$d/draft.md"
 grep -E 'small − TrainPrior|small advantage' "$d/deltas.md"
 grep 'Gaussian|' "$d/secondary.md"
 if [[ "$COUNT_ID" == 159 ]]; then cat "$d/validity.md" "$p/count_dark.py"; else head -11 "$res/reports/E157.md"; cat "$p/budget_run.py" |head -58; fi
 tail -34 "$p/count_report.py"
} | timeout 180 claude -p --model fable --effort high --tools "" >"$res/checks/E$COUNT_ID-review.md" 2>"$res/checks/E$COUNT_ID-review.err"
