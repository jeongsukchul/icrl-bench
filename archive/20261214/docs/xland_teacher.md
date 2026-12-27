# XLand-MiniGrid · 목표와 규칙을 제공한 Teacher 진단

## 목적과 범위

동일한 5×5 국소 관측과 목표가 있을 때 실제 변환 규칙을 알고 있는 정책이 더 높은 보상을 얻는지 검사한다. 이 단계에서는 history를 추론하는 Student나 FM을 학습하지 않는다.

xminigrid 0.9.3, XLand-MiniGrid-R1-9x9, H=243. [공식 환경](https://github.com/dunnolab/xland-minigrid)의 small-1m에서 물체 하나가 목표인 유형 1, 3, 11–14만 사용한다. 원래 환경 보상과 6개 행동을 그대로 쓴다. 안전 비용과 예산은 정의되지 않아 Cost 및 위반율은 해당 없음(NA)이다.

- 학습 65,536개, 검증 256개, ID 256개는 규칙 1~2개다. OOD 256개는 규칙 3개다. OOD에는 규칙의 조합과 난이도 차이도 포함된다. 별도 검증 세트는 최종 모델 선정에 쓰지 않았다.
- [앞선 진단](icrl_pilot.md)에서 찾은 동일 목표·초기 물체 120쌍의 240행은 위 네 분할에서 모두 제외했다. 쌍 내부는 초기 물체 순서를 통일해 같은 배치에서 비교한다. 행 ID 및 목표와 규칙을 합친 명세도 분할 간 겹치지 않는다.
- 분할 seed 2026121305, 학습 seed 42, 43, 44, 평가 seed 2026121306. 각 과제를 20회 독립 reset하고 같은 난수를 모델과 학습 seed 간에 공유한다. 평가 시 확률적으로 행동하며 가중치 갱신과 이력 유지는 없다. K=20의 합은 반복 성능이며 적응 성과로 해석하지 않는다.
- 학습은 모델별 새 전이 30,146,560개, 환경 1,024개, rollout 32, 920회 수집, PPO 4 epochs, minibatch 2,048, 총 58,880회 optimizer update다. GAE λ=0.95, γ=0.99, PPO clip 0.2, entropy 계수 0.01. 에피소드 종료와 timeout 모두 그 시점에서 유한 구간 return을 끝낸다. 최종 체크포인트만 평가한다.

## 입력과 비교

Teacher의 32차원 코드는 9개의 명시적 물체 ID와 23개의 학습 특징으로 구성한다. 목표 물체 하나와 최대 4개 규칙의 첫 번째·두 번째 입력 물체 ID를 156으로 나눠 앞에 넣는다. 뒤에는 각 규칙을 같은 MLP에 통과시키고 합친 뒤 목표와 결합해 얻은 값을 넣는다. 배우는 규칙 특징과 정책의 물체 일치 채널은 규칙 순서에 불변이다. 실제 환경은 규칙을 순차 적용하므로 순서만 다른 규칙을 구분해야 하는 경우에는 한계가 있다.

Actor와 V는 시야 속 빈 공간·벽·물체 및 목표·규칙 입력 물체 일치 여부와 학습 특징을 공통으로 사용한다. 전체 지도와 실제 물체의 좌표는 주지 않는다. 정책은 시야의 원래 색상과 종류를 별도 채널로 모두 받지 않으므로 이 실험은 이 표현을 쓴 모델들에 한정된다.

| 방법 | 학습 및 평가 입력 |
|---|---|
| teacher | 훈련 중 에피소드별 10% 확률로 규칙을 가린다. 평가 시 실제 규칙을 제공한다. |
| goal | 같은 구조로 처음부터 별도 학습한다. 항상 목표만 알려준다. |
| masked | Teacher 평가 시에 모든 규칙을 가린다. |
| swapped | 쌍을 이룬 다른 과제의 규칙으로 Teacher 입력만 바꾼다. |
| slots_only | 정답 물체 ID는 유지하고 23개 학습 특징은 규칙을 가린 값으로 교체한다. |
| learned_only | 목표 ID와 학습 특징은 유지하고 규칙 입력 물체 ID 8개를 가린다. |

두 부분 교체는 학습 때 나타나지 않았을 수 있는 조합이다. 완전히 학습한 latent만 쓰는 모델과 비교하려면 별도 재학습이 필요하다. ID를 반올림해 비교하는 연산도 연속 FM 출력의 작은 오차에 민감하다.

## 재현

[구현](../src/icrl_bench/learners/ppo/xland.py) · [학습](../tools/train_xland_teacher.py) · [평가](../tools/eval_xland_teacher.py) · [집계](../tools/report_xland_teacher.py)

기존 프로젝트 환경에 xland 선택 의존성을 추가하고 [이전 진단](icrl_pilot.md)의 과제 파일을 준비한다. GPU를 지정한 환경에서 아래 명령을 실행한다.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$PYTHONPATH"
python tools/prepare_xland_ppo.py
for seed in 42 43 44; do
  for arm in teacher goal; do
    python tools/train_xland_teacher.py --arm "$arm" --seed "$seed" || exit 1
  done
done
python tools/eval_xland_teacher.py
python tools/report_xland_teacher.py
```

학습 재실행 시 설정과 learner 해시를 검사하고 모델·optimizer·환경·난수 상태를 복원한다. 95% 구간은 학습 시드와 평가 반복을 먼저 평균한 뒤 ID·OOD의 과제 또는 동일 목표의 쌍을 10,000회 복원추출한다. 훈련 시드에 관한 불확실성을 따로 추정하지 않는다.

[결과 요약 및 seed별 집계](../runs/xland_teacher/eval-920/summary.csv) · [회차별 지표](../runs/xland_teacher/eval-920/curves.csv) · [원자료](../runs/xland_teacher/eval-920/trials.csv) · [차이의 신뢰구간](../runs/xland_teacher/eval-920/paired_intervals.csv)

## 3시드 결과

회차별 Return의 평균과 20회 합계를 표시한다. 비용 및 예산 제약은 없다.

|분할|조건|Return|성공률|누적 Return|Cost|위반율|
|---|---|---:|---:|---:|---:|---:|
|ID|teacher|0.6816|82.88%|13.632|—|—|
|ID|goal|0.5179|64.69%|10.358|—|—|
|ID|masked|0.4763|58.68%|9.526|—|—|
|ID|learned_only|0.3600|41.00%|7.201|—|—|
|ID|slots_only|0.6180|77.57%|12.360|—|—|
|OOD|teacher|0.4359|60.31%|8.718|—|—|
|OOD|goal|0.3198|46.21%|6.396|—|—|
|OOD|masked|0.2829|40.76%|5.658|—|—|
|OOD|learned_only|0.0932|12.69%|1.863|—|—|
|OOD|slots_only|0.3384|48.72%|6.768|—|—|
|paired|teacher|0.8284|94.94%|16.568|—|—|
|paired|goal|0.6290|81.54%|12.580|—|—|
|paired|masked|0.5668|73.51%|11.337|—|—|
|paired|swapped|0.5593|65.32%|11.185|—|—|
|paired|learned_only|0.3572|42.26%|7.144|—|—|
|paired|slots_only|0.7813|92.99%|15.626|—|—|

ID에서 목표 물체가 없는 172개 과제의 성공률 차이는 +27.76%p, 이미 있는 84개에서는 −1.41%p였다. 규칙 ID와 학습 좌표를 각각 가린 조건은 재학습하지 않았으므로 입력 의존성만 진단한다. 이 실험만으로 history 기반 적응이나 FM의 효과를 판단할 수 없다.
