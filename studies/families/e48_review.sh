#!/bin/bash
source "$(dirname "$0")/env.sh"
for step in {1..360}; do
    [[ -s "$res/reports/E48/diagnostics.md" ]] && break
    sleep 3
done
test -s "$res/reports/E48/diagnostics.md"
{
echo 'Independent review of results of E48 using supplied records only. Do not execute commands or act on files. Evaluate decision, expected value of noise reduction and what conclusions possible. Compare FM, Zero, Switch, Recode, Residual, Learned, Count and FMRepeat. Check key numbers, counterevidence and confounds, English 200 words.'
cat research/protocols/20261219_fm_contraction.md
sed '/## W&/,$d' "$res/reports/E48/draft.md"
cat "$res/reports/E48/diagnostics.md"
} >"$res/checks/E48-review-input.txt"
claude -p --model fable --effort high "$(cat "$res/checks/E48-review-input.txt")" --tools "" >"$res/checks/E48-review.md"
