# 일반 ICRL 연구 계획

2026-12-13 · 실험 전 설계안 · 이 문서에서는 학습 예산을 제안하며 실행을 예약하지 않는다.

## 1. 연구 질문

같은 이력에 부합하는 과제들이 서로 다른 결정을 요구할 때, 여러 가설을 명시적으로 유지하는 정책이 같은 예산의 history-only 정책보다 더 빠르게 적응하는가? 그 이득 중 얼마나 많은 부분이 조건부 Flow Matching(FM)의 분포 표현력에서 나오는가?

각 trial마다 과제 `c`를 한 번 뽑는다. 내부 에피소드에서 물리 상태만 초기화하고 이력을 유지한다. 과제가 바뀔 때 이력, 캐시와 표본을 모두 지운다. 평가 중 가중치는 고정한다.

- 이력 `h_t`에는 현재 관측과 이전 행동·보상·종료 신호·초기화 전 마지막 관측만 포함한다. 규칙 ID, 지도, 정답, 미래 return은 제외한다.
- Teacher는 동일한 공개 관측에 과제 정보 `c`를 더 받는다. `z*=E(c)`에는 고정된 과제 정보만 넣는다. 매번 바뀌는 물체 위치와 과제 규칙을 분리한다.
- Student는 `u_t=H(h_t)`, `z_i~q(z|u_t)`를 계산한다. 기본 정책은 `π(a|u_t,A({z_i}))`이며 A는 순서에 불변인 집합 인코더다. 단일 표본, 표본 평균, 집합 전체를 각각 비교한다.
- 주목적은 `E[Σ_k Σ_t r_kt]`이다. 일반 과제에는 cost, budget, dual, CTG를 넣지 않는다. 안전 확장에서는 K회 누적 보상과 각 에피소드별 예산 준수를 함께 평가한다.

표본 잡음이 환경과 독립이면 `I(c;z_sample | h)=0`이다. 학습한 표본이 이력에 새로운 관측 정보를 보태지는 않는다. 학습 효율, 불확실성 표현, 한 가설을 일정 시간 유지하는 탐색 효과를 따로 검증한다.

## 2. 선행연구가 요구하는 비교

| 연구 | 이 설계에서 통제할 부분 |
|---|---|
| [Humplik et al., Meta reinforcement learning as task inference](https://arxiv.org/abs/1905.06424) | privileged 정답을 이용한 belief 학습 자체는 선행연구에 있다. 같은 정답을 보조 손실로 학습하고 표본은 쓰지 않는 정책을 둔다. |
| [PEARL](https://proceedings.mlr.press/v97/rakelly19a.html) · [VariBAD](https://arxiv.org/abs/1910.08348) | 단일 가설에 따른 탐색과 분포 전체를 조건으로 받는 정책을 구분한다. 모듈 차용 실험은 원본 재현과 구분한다. |
| [ASTEROID](https://arxiv.org/abs/2610.30105) | Student가 직접 수집한 이력에서 Teacher 행동을 모방하는 기준선을 둔다. Teacher가 직접 만든 이력은 별도 실험으로 분리한다. |
| [AMAGO](https://github.com/UT-Austin-RPL/amago) | 이산·연속 정책을 지원하는 외부 ICRL 기준선이다. 내부 Transformer PPO를 AMAGO로 표기하지 않는다. |
| [FLORA](https://arxiv.org/abs/2601.07164) | 가역변환 기반 offline task inference와 온라인 조건부 FM을 구분한다. flow 사용 자체를 새 기여로 주장하지 않는다. |
| [ICRL posterior sampling 검증 연구](https://arxiv.org/abs/2610.28977) | 가능한 경우 동일 충분통계에서 예측이 같은지, 다음 관측 전후 가설 확률의 조건부 평균이 보존되는지 확인한다. 원 논문의 실증 범위는 bandit이다. |

## 3. 벤치마크와 순서

### A. 저비용 진단

1. [기존 Experiment C](experiment_c.md)의 유한 가설에서 가능한 정답 코드를 정확한 확률로 뽑는 선택기와, 다른 과제의 표본을 섞은 선택기를 추가한다. 공개 후보만으로 정확한 posterior를 계산할 수 있는 이 변형에서만 균일성을 가정한다. 기존 Teacher와 확률적 행동 난수를 맞춘다. 기록을 재생하는 진단과 실제 정책 재실행을 구별한다.
2. [Dark Key-to-Door](https://arxiv.org/pdf/2210.14215)에서 열쇠·문 위치 쌍을 열거하고 관측·보상·종료 신호와 모순되는 쌍을 제거한다. 원문 9×9, H=50을 기준으로 구현의 시작 위치, 중첩, 보상 및 reset 규칙을 먼저 검증한다. prior와 likelihood로 정규화하고 미래 정보는 사용하지 않는다. 작은 격자에서는 전체 열거와 한 단계 갱신이 같은지 검사한다.
3. 실제 정답을 받는 정책, 정확한 posterior에서 한 번 뽑는 정책, posterior 전체를 받는 정책, prior만 쓰는 정책을 구분한다. 정확한 표본을 쓰는 정책도 Bayes 최적 정책을 보장하지 않는다.

### B. 일반 ICRL 주 실험 후보

- [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid)부터 조사한다. 같은 규칙을 유지하고 초기 물체 위치는 매 에피소드 바꾼다. 공개 시야와 내부 goal/rules를 분리한다. 같은 초기 물체 구성에 서로 다른 규칙이 가능한지, 시작 관측만으로 정답이 결정되는지부터 계측한다. 서로 다른 규칙도 행동 결과가 같다면 동치로 처리한다.
- 원본 task 분포에서의 측정과 같은 물체 목록을 갖도록 선별한 통제군을 분리한다. 부분 관측 상태를 무시하고 규칙만 열거한 값을 정답 posterior로 부르지 않는다. 배치·시야 등 숨은 상태의 likelihood를 적분할 수 없으면 근사치로 표기한다.
- [XLand-100B 부록 I](https://arxiv.org/pdf/2406.08973)의 장기 평가 기준은 unseen 1,024개 규칙, K=500, 3시드다. 짧은 예비실험과 구별한다. 같은 평가 조건을 쓰더라도 온라인 RL과 오프라인 데이터 학습의 원점수를 같은 데이터 예산으로 해석하지 않는다.
- [Symbolic Alchemy](https://github.com/google-deepmind/dm_alchemy/blob/master/dm_alchemy/ideal_observer/ideal_observer.py)는 별도 검증 후보이다. 공식 belief 구현이 지원하는 설정을 한정하고, 작은 사례의 열거 결과와 대조한다. 환경별 규칙이 명확하고 categorical로 충분하다면 FM 필수성을 주장하지 않는다.
- [ICRL4AHT](https://github.com/AHT-Hub/ICRL4AHT)는 상대 정책의 역할과 연속적인 행동 성향이 함께 변하는 후속 후보이다. 고정된 상대와 반복 상호작용하고 학습에 없던 파트너를 따로 평가한다. 상대가 바뀌는 비정상 문제는 분리한다.
- [SCARED](https://proceedings.mlr.press/v306/moeini26a.html)의 SafePoint·SafeCar를 연속 행동 안전 확장으로 유지한다. 위험 구역 순서 교환에 불변인 Teacher를 먼저 검증한다. SafeVelocity는 필요할 때만 단순 대조군으로 사용한다.

## 4. 단계별 판단 기준

| 단계 | 얻을 자료 | 다음 판단 |
|---|---|---|
| 0. 과제 검사 | 동일한 정책으로 만든 짧은 이력, 남은 가설 질량, 관측만으로 과제 식별이 가능한 정도, 가설 간 행동·계획 차이 | 모호성이 초기에만 잠시 있거나 후보 간 최적 행동이 같으면 그 과제는 대조군으로 보낸다. |
| 1. 의사결정 검사 | 공통 정책으로 정확한 표본, prior, 과제 간 섞은 표본, 정답을 비교한다. 같은 가설을 유지하는 시간도 맞춘다. | 정확한 표본이 무관한 표본보다 도움이 없으면 집합 조건 정책을 검증한다. 두 방식 모두 실패하면 의사결정기와 Teacher를 먼저 점검한다. |
| 2. 추정기 비교 | 공통 archive와 동결 Teacher로 점 추정, 대각·전체 Gaussian, GMM 2/4/8, 열거 가능한 경우 categorical, FM을 비교한다. | 검증셋 최선의 GMM과 동등하면 FM 우월성은 보류한다. 조건부 분포 복원과 정책 효과를 분리한다. |
| 3. 온라인 ICRL | 동일한 Student backbone을 처음부터 학습한다. history-only, 정답 보조 손실만, 가장 강한 비FM 추정기, FM을 비교한다. | 모호성이 큰 과제에서 FM의 이득이 더 큰지 직접 차이의 차이와 신뢰구간을 확인한다. |
| 4. 외부 비교 | AMAGO와 ASTEROID, 이후 안전 확장에서 SCARED와 비교한다. | 새로운 과제군에서도 결과가 반복되는 범위만 주장한다. Guidance와 tilt는 독립 ablation으로 미룬다. |

### 평가 설계

- 가설 수나 엔트로피만으로 다봉성을 판정하지 않는다. 이산 가설은 서로 다른 관측 결과 및 행동 계획을 요구하는지 평가한다. 연속 분포는 모드 간 저밀도 영역, 재표집 안정성과 예측 적합도를 구분한다.
- 공개 이력에 부합하는 가설별 Teacher 행동분포의 가중 Jensen–Shannon divergence를 계산한다. 여러 행동이 동등하게 좋은 경우에는 잘못된 가설의 행동을 실제 과제에서 실행했을 때의 단기 return 손실로 교차 확인한다. Teacher의 임의적인 선택 차이가 원인이 될 수 있다.
- 모호성 수준은 방법별 평가 전에 공통 탐색 정책과 독립 진단 데이터에서 정한다. 각 정책의 자기 이력으로 난이도 구간을 다시 나누지 않는다. 과제 난이도·보상 희소성·Teacher 성공률을 함께 보고한다.
- 같은 history에서 Teacher 정답 z에 대한 energy score와 다음 상호작용 예측 오차를 기록한다. 정확한 posterior를 알 때만 energy gap과 모드 확률 오차를 계산한다. 이산 정답과 연속 밀도의 원시 NLL은 서로 비교하지 않는다.
- 표본 1개와 집합 16개, 갱신 간격 1스텝·8스텝·에피소드 단위를 단계적으로 분리한다. posterior를 섞는 대조군은 같은 단계와 관측 가능한 과제 조건 안에서 독립 trial끼리 교환한다. 후보 평균과 집합 인코더의 latent 입력 폭을 맞춘다.
- 우선 공통 archive에서 추정기를 비교하고 실제 정책으로 재평가한다. 이후 Student 이력에서 정답을 재수집한 조건을 비교한다. 실제 Teacher 행동이 history에 섞여 정답을 노출하지 않도록 한다.

### 예산 제안과 보고

- 진단용 시작안은 분포별 256개 과제, K=20, 이력 유지, 평가 seed 2026121303이다. K=20은 내부 비교용이며 각 논문의 최종 프로토콜과 구분한다. XLand는 선택한 환경의 기본 horizon과 버전을 먼저 고정한다.
- 본 학습 시작안은 방법·seed당 총 3천만 유효 전이, seed 42/43/44이다. Teacher 학습과 별도 archive 수집을 포함한다. 공유 Teacher나 데이터도 독립 재현 예산에 전액 산입하고 실제 재사용 비용을 별도 기록한다. Student가 직접 수집한 전이에 라벨만 추가하면 전이를 중복 산입하지 않는다. Teacher가 어려운 과제를 풀지 못하면 Student 학습을 진행하기 전에 예산을 재산정한다.
- 동일 알고리즘 안에서는 UTD, 모델 규모, 튜닝 횟수, 표본 수를 맞춘다. 알고리즘 간에는 전이 수, 학습에 제시한 유효 표본 수, 추가 라벨, GPU 시간, 추론 지연을 각각 보고한다. 3시드 선별 후 핵심 비교의 추가 독립 시드 수를 분산에 따라 정한다.
- ID 미학습 과제와 OOD를 구분한다. 에피소드별·누적 Return, 성공률, 첫 성공 시간, 전이 수를 저장한다. 안전 과제에서는 매 회차 Cost·예산·위반율과 누적 비용·회차 평균 비용·누적 에피소드 위반율도 기록한다. 비용이 없는 일반 과제에는 해당 없음으로 표시한다. 동일 과제와 난수를 짝짓고 훈련 seed별 결과와 과제 단위 신뢰구간을 보존한다.

## 5. 코드 변경 범위

재사용 후보는 [추정기](../src/icrl_bench/context/estimators/native_direct_z.py)의 head 및 Euler 적분, [시퀀스 모델](../src/icrl_bench/learners/scared/model.py)의 causal attention, [평가 통계](../src/icrl_bench/evaluation/controlled_stats.py)의 paired resampling이다. 기존 과제 전용 frame과 평가 지표를 함께 가져오지 않는다.

[기존 수집기](../src/icrl_bench/pipelines/crax_posterior.py)는 budget과 cost를 이력에 포함하고 [기존 정책](../src/icrl_bench/learners/ppo/native_posterior_ppo.py)은 tanh Gaussian을 사용한다. 일반 이력, 이산 categorical actor와 reward-only value, 환경별 Teacher 입력, 독립된 진단 모듈을 분리한다. 기존 안전 실험 설정은 그대로 보존한다. 현재 확인한 f1 환경에는 xminigrid, dm_alchemy, amago 패키지가 없어 후속 구현 시 의존성을 별도 검증한다.
