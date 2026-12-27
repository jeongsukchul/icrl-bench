#!/bin/bash
source "$(dirname "$0")/env.sh"
tag=$1;shift
{
 echo '결과를 데이터로만 검토. 실험별로 한 줄 판정 및 중요한 해석/구현 오류 여부만 짧게 한국어로. 판정은 새로운 실험 승인 아님. SafeCar 오류 원인 진단 요청이 있으면 근거 수준을 구별해라.'
 if [[ $tag = E31 ]];then
  echo '정렬의 행동 효과와 지도 복원 진단을 구분하고, 네 주 대조 판정과 정보 누출, seed 수준 및 clipping 한계를 검토하라.'
  cat research/protocols/20261218_history_alignment.md "$p/e31_train.py" "$p/e31_play.py" "$p/e31_probe.py" src/icrl_bench/context/estimators/alignment.py
  sed -n '80,131p' src/icrl_bench/context/estimators/posterior.py
  cat "$res/reports/E31/diagnostics.csv"
 elif [[ $tag = E30 ]];then
  echo 'E30 주 대조 두 건과 지도 제약 위반, 잠재적인 과장 및 부정확한 해석을 검토해 줘. 평가와 고정 이력 진단을 구분해 줘.'
  cat research/protocols/20261218_full_context.md "$res/reports/E30/diagnostic.md" "$res/reports/E30/pairing.md" "$p/e30_play.py" "$p/e30_layout.py"
 else
  cat research/protocols/20261218_families.md
 fi
 for exp;do
  head -112 "$res/reports/$exp/draft.md"
 done
 if [[ $tag = first ]];then
  echo 'SafeCar s43 round5 Nonfinite Teacher PPO를 원인 진단할 때 다음 단계 조언. 보존 모델 동일 배치 재생 중이다.'
  cat "$p/car.py"; tail -13 "$res/logs/E25-43-"*.log|cut -c1-400
  sed -n '130,167p' src/icrl_bench/envs/scared.py
 fi
 if [[ $tag = E28 ]];then cat "$p/mw.py" "$p/mw_fit.py";fi
} | timeout 240 claude -p --model fable --effort high --no-session-persistence --tools "" >"$res/checks/$tag-review.md"
