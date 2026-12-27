#!/bin/bash
source "$(dirname "$0")/env.sh"
tag=$1;shift
{
 echo 'Review the results as data only. For each experiment, give only a one-line verdict and whether there are important interpretation/implementation errors, briefly and in English. A verdict is not an approval of new experiments. If asked to diagnose the cause of the SafeCar error, distinguish the level of evidence.'
 if [[ $tag = E31 ]];then
  echo 'Distinguish the action effect of alignment from the map-reconstruction diagnostic, and review the four primary-contrast verdicts, information leakage, the seed level, and the clipping limit.'
  cat research/protocols/20261218_history_alignment.md "$p/e31_train.py" "$p/e31_play.py" "$p/e31_probe.py" src/icrl_bench/context/estimators/alignment.py
  sed -n '80,131p' src/icrl_bench/context/estimators/posterior.py
  cat "$res/reports/E31/diagnostics.csv"
 elif [[ $tag = E30 ]];then
  echo 'Please review the two E30 primary contrasts, map-constraint violations, and potential overstatement or inaccurate interpretation. Please distinguish evaluation from the fixed-history diagnostic.'
  cat research/protocols/20261218_full_context.md "$res/reports/E30/diagnostic.md" "$res/reports/E30/pairing.md" "$p/e30_play.py" "$p/e30_layout.py"
 else
  cat research/protocols/20261218_families.md
 fi
 for exp;do
  head -112 "$res/reports/$exp/draft.md"
 done
 if [[ $tag = first ]];then
  echo 'Advice on the next step for diagnosing the cause of the SafeCar s43 round5 Nonfinite Teacher PPO. The preserved model is being replayed on the same batch.'
  cat "$p/car.py"; tail -13 "$res/logs/E25-43-"*.log|cut -c1-400
  sed -n '130,167p' src/icrl_bench/envs/scared.py
 fi
 if [[ $tag = E28 ]];then cat "$p/mw.py" "$p/mw_fit.py";fi
} | timeout 240 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/$tag-review.md"
