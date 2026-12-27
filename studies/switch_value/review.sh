#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
o=runs/track_a_1215/switch_value_1217
{
cat <<'EOF'
독립 검토. 도구 접근 금지. 한국어 250단어 이내. 다음 사전 계획과 실행 코드, 결과를 대조. 실제 구현 오류/평가 누출, 당장 수정할 점, 가장 강한 반례와 다음 판별 1개. 과제별로 OOD과 ID 주 비교, 즉시 효과 및 이후 효과의 해석을 점검. E13 자료 없으면 E14 E15만 다루세요. E13은 첫 시도 A/A 불일치로 vmap으로 두 모델을 같은 연산 경로로 바꿨습니다.
EOF
cat research/protocols/20261217_switch_value.md studies/switch_value/score.py
for e in "$@"; do
 cat "studies/switch_value/$e.py" "$o/reports/$e/contrasts.csv"
 grep ',mean,' "$o/reports/$e/summary.csv"
done
} | timeout 180 claude -p --model fable --effort high --tools "" --no-session-persistence >"$o/logs/$1-review.tmp"
for e in "$@"; do cp "$o/logs/$1-review.tmp" "$o/logs/$e-review.txt"; done
cat "$o/logs/$1-review.txt"
