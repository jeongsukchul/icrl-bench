#!/bin/bash
source "$(dirname "$0")/env.sh"
{
 echo 'Please independently review the additional E28 post-hoc analysis and its interpretation. We are deciding now whether to expand training. The new analysis only compared the goal-coordinate error of the same saved history and an empty history under the same noise. Not a new rollout. In at most 6 lines, review the interpretation that some improvement in goal estimation is observed on ID but that neither a Gaussian/FM ordering nor OOD generalization is supported, and whether a separate retention verification is needed before expanding training. For reference, SafeCar s43 had all fields finite in the checkpoint re-collection and is being retried including PPO.'
 head -58 "$res/reports/E28.md"
 cat "$p/mw.py" "$p/mw_fit.py" "$p/mw_audit.py" "$res/checks/E28-audit.txt"
} | timeout 160 claude -p --model fable --effort high --no-session-persistence --tools "" > "$res/checks/E28-audit-review.md"
