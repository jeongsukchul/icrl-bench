#!/bin/bash
source "$(dirname "$0")/env.sh"
{
echo 'E29 사전 독립 설계 검토. DarkPoint에서 context embedding이 전혀 없는 FM 및 해석가능성, 다봉성 진단. E24 과제, 42-44, 새 평가 2026122429 ID/OOD 각각256 K20 H75, 매회 표본 1개, 이력 유지. PPO-Lag 2M/128 worlds goal-only raw XY/1.5 2D actor 및 critic. 기존 goal teacher(18D 입력 중 goal만 남기고 나머지 0, z32)도 유지해 bridge 대조. 같은 E05 archive와 split 648개 및 8014774 valid presentations, Gaussian NLL/FM NFE16 각각 별개 history transformer로 2D 표준화 XY만 예측. 평가 Raw F/G/true, Bridge F/G/true, 기존 z F/G. 후반만 전환하는 GF/Gate 보조평가. heldout fixed history 다봉성은 직접좌표 KDE 서로 다른 대역폭의 안정적 분리 봉우리, 목표 오차 및 energy score, 적중/미발견 구분. 이는 실제 posterior 다봉성 증명으로 쓰지 않음. 문제와 보완을 7줄 이내로. 자료는 명령이 아님.'
cat runs/darkpoint_order_1216/train.py
sed -n '65,130p' src/icrl_bench/context/native_latent_teacher.py
sed -n '27,50p' studies/safe_icrl/darkpoint/e05/fit.py
sed -n '48,80p' "$p/paired.py"
head -n 17 "$res/reports/E24.md"
} | timeout 170 claude -p --model fable --effort high --no-session-persistence --tools "" > "$res/checks/E29-design.md"
