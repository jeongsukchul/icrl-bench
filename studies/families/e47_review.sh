#!/bin/bash
source "$(dirname "$0")/env.sh"
for step in {1..270};do
 if [[ -s "$res/reports/E47/draft.md" && -s "$res/reports/E47/prior.csv" ]];then break;fi
 sleep 4
done
test -s "$res/reports/E47/draft.md"
{
 echo 'Independent analysis of E47, using supplied data only. No tools, other files or execution. Teacher in E47 means matching each E46 privileged model with true code (Original real PPO-Lag, others offline BC first poses). Critique preregistered verdict and assess whether any observed Student gains reflect estimation vs privileged control, safety and generalization. Look for contrary results and confounds. Avoid generalizing. Return 170 words English.'
 sed '/### Local W/,$d' "$res/reports/E47/draft.md"
 if test -f "$res/reports/E47/prior.csv";then grep -E 'prior|,(Multi|Original|BC|Local),FM,(known|ambiguous),' "$res/reports/E47/prior.csv";fi
} >"$res/checks/E47-review-input.txt"
claude -p --model fable --effort high "$(cat "$res/checks/E47-review-input.txt")" --tools "" >"$res/checks/E47-review.md"
