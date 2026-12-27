# Experiment C · DarkPoint에서 가설 수의 효과

질문은 두 개다. 가능한 목표가 늘면 FM이 단일 Gaussian보다 Teacher latent의 조건부 분포를 잘 복원하는가? 같은 정책으로 그 표본을 실행할 때도 목표 도달이 늘고 예산 위반이 줄어드는가?

## 공개 정보와 평가 범위

CRAX DarkPoint의 물리, 목표 판정, 위험 구역 비용과 종료 규칙을 사용한다. 추가 공개 정보는 후보 좌표 목록과 행동당 최대 5회 물리 검사 시점의 위치·성공 여부다. 위험 구역 8개는 모든 가설에 공통이다. 실험자가 공개하는 후보는 (±x, ±y)의 부분집합이며 정답을 포함한다. 순서는 공개하지 않는다. x, y는 각각 ID [0.55, 0.88], OOD [0.94, 1.16]에서 독립적으로 뽑는다. OOD는 추정기 학습 범위를 기준으로 한다.

관측한 위치에서 각 후보의 성공 판정이 실제 성공 비트와 일치할 때만 남긴다. 목표의 실제 인덱스는 시뮬레이터, Oracle 및 사후 검증에만 사용한다. 성공 전에도 다른 후보 위치에서 실패하면 그 가설을 제거할 수 있다. 모든 남은 가설은 동역학과 비용이 같고 사전확률이 같으므로 조건부 확률도 같다. 물리 상태와 예산은 에피소드마다 초기화하고 생존 마스크는 유지한다. 정책은 이전 Teacher 시연을 보지 않는다.

## 학습과 선택

공통 Teacher를 동결하고 18개 배치 좌표를 1.5로 나눠 32차원 z로 인코딩한다. 추정기 입력은 x, y와 생존 마스크 4비트다. 가능한 비어 있지 않은 마스크 15개 중 하나를 균등하게, 그 안에서 정답 하나를 균등하게 뽑는다. 정규화한 z를 예측하는 Point(MSE), 대각 Gaussian(NLL), 조건부 FM(선형 보간 속도 MSE)을 같은 표본으로 학습한다. 각 seed마다 배치 256으로 3,000회 갱신한다. 추정기 학습에 추가 환경 전이는 없다. 하나의 optimizer에서 세 손실을 합산하고 전체 gradient norm을 2로 제한한다.

Gaussian과 FM은 과제별 고정 잡음 16개를 사용한다. FM은 Euler 16회로 적분한다. 각 에피소드 시작 및 8스텝마다 한 표본을 선택한다. FM은 균일 선택, Tilt는 공개 상태와 각 후보를 넣은 Teacher 비용 V에 양의 부호를 써서 softmax(V / 0.4053)로 선택한다. 위험이 높은 가설을 더 자주 고르는 실험이다. 선택된 z를 같은 확률적 Teacher 정책에 넣는다. Oracle은 실제 z를 사용한다.

## 지표와 해석

- 분포별 별도 2,048개 질의에서 정확한 조건부 분포 Q와 16개 표본의 경험분포 P를 비교한다. Energy gap은 E‖X−Y‖ − ½E‖X−X′‖ − ½E‖Y−Y′‖이며 X는 P, Y는 Q에서 독립 추출한다. 작을수록 좋다. 16개 표본의 유한 표본 오차도 포함한다.
- 네 중심의 최소 거리 25% 이내에 표본이 하나 이상 있는 정답 모드의 비율이 coverage다. 15%, 40%도 함께 기록한다. TV는 네 구와 그 밖의 영역으로 이산화한 값이다. 정확한 평균과 전체 공분산을 제공한 Gaussian은 분포 진단 전용이다. 범위 제한 전 모멘트를 맞춘다.
- 평가 seed 2026121303, 추정기 seed 42, 43, 44, 분포별 공통 32과제, K=20, H=75. 에피소드 Return은 목표 달성 0/1이다. 비용은 위험 구역에 들어간 물리 검사 횟수다. 각 과제의 예산은 [10,50]에서 뽑고 매 에피소드 독립 적용한다. 누적 위반율은 지금까지 완료한 에피소드 중 예산 초과 비율이다.
- paired.csv는 과제별로 추정기 seed를 먼저 평균하고 같은 과제 32개를 10,000회 복원 추출한 95% 구간이다. 4-1은 두 방법의 차이가 초기 가설 수 1에서 4로 바뀔 때 얼마나 달라지는지 나타낸다. 다중비교 보정은 하지 않았다.
- 고정된 한 Teacher와 추가 관측이 있는 통제 실험이다. 실제 DarkPoint history가 얼마나 자주 다봉형인지, SCARED를 재학습하면 어떤 효과가 있는지는 별도 검증이 필요하다.

## 실행

SOURCE는 teacher/policy.msgpack과 teacher/fit.json을 포함하는 preparation 폴더다. CRAX_ROOT는 crax 패키지의 상위 폴더다.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
for stage in fit diagnose rollout report; do
  python tools/run_multimodality.py "$stage" --source "$SOURCE" --output runs/experiment_c || exit 1
done
python tools/plot_multimodality.py runs/experiment_c
```

[설정](../configs/studies/darkpoint/multimodality.yaml) · [추정기](../src/icrl_bench/context/estimators/controlled.py) · [환경](../src/icrl_bench/pipelines/controlled.py) · [진단](../src/icrl_bench/evaluation/controlled.py)

## 결과 파일

| 파일 | 내용 |
|---|---|
| experiment-c.pdf | 분포 비교와 ID·OOD, 초기 가설 수별 20회 적응 곡선 |
| means.csv | 시드 평균의 회차별 Return, 비용, 위반율, 누적값, 식별률 |
| curves.csv | 위 지표의 시드별 원자료 |
| trials.csv | 과제별 매 회차의 Return, 비용, 예산, 위반, 종료 시 남은 가설 수 |
| diagnostics.csv | 분포 거리, 모드 회복률, 지지집합 이탈과 유효 표본 수 |
| paired.csv | 두 방법의 차이와 과제 단위 부트스트랩 구간 |

resolved는 공개 증거만으로 가설이 하나가 된 과제의 비율이다. Oracle도 이 통계는 같은 공개 필터로 측정하지만 실제 행동 선택에는 처음부터 정답을 제공한다. Teacher 비용으로 가중한 뒤에는 정확한 사후분포와의 거리가 커질 수 있다. 이는 기울인 분포의 목표 자체가 다르므로 정책 성능과 분리해 해석한다.
