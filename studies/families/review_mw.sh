#!/bin/bash
source "$(dirname "$0")/env.sh"
{
 echo 'E28 추가 사후분석과 해석을 독립 검토해 주세요. 지금 학습 확대 여부를 판단합니다. 새 분석은 같은 저장 이력과 빈 이력의 목표 좌표 오차만 같은 난수로 비교했습니다. 새로운 rollout 아님. ID에서 일부 목표 추정 개선이 관찰되지만 Gaussian/FM 우열, OOD 일반화는 지지하지 않는다는 해석, 훈련 확대 전 별도 유지검증 필요성 여부를 6줄 이내로 검토하세요. 참고로 SafeCar s43은 checkpoint 재수집에서 모든 필드가 유한했고 PPO 포함 재시도 중입니다.'
 head -58 "$res/reports/E28.md"
 cat "$p/mw.py" "$p/mw_fit.py" "$p/mw_audit.py" "$res/checks/E28-audit.txt"
} | timeout 160 claude -p --model fable --effort high --no-session-persistence --tools "" > "$res/checks/E28-audit-review.md"
