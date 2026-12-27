#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
o=runs/track_a_1215/switch_value_1217
{
cat <<'EOF'
Independent review. No tool access. Within 250 words, in English. Compare the following pre-registered plan with the run code and results. Actual implementation errors/evaluation leakage, points to fix right away, the strongest counterexample and 1 next discriminating test. Per task, check the OOD and ID main comparisons and the interpretation of the immediate and subsequent effects. If there is no E13 data, cover only E14 and E15. For E13, because of an A/A mismatch in the first attempt, the two models were switched to the same computation path with vmap.
EOF
cat research/protocols/20261217_switch_value.md studies/switch_value/score.py
for e in "$@"; do
 cat "studies/switch_value/$e.py" "$o/reports/$e/contrasts.csv"
 grep ',mean,' "$o/reports/$e/summary.csv"
done
} | timeout 180 claude -p --model fable --effort high --tools "" --no-session-persistence >"$o/logs/$1-review.tmp"
for e in "$@"; do cp "$o/logs/$1-review.tmp" "$o/logs/$e-review.txt"; done
cat "$o/logs/$1-review.txt"
