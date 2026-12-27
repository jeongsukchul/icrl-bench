# safe-rl-bench 디렉토리 설계안

저장소 이름은 `safe-rl-bench`로 제안합니다. Python 패키지 `safe_racing`과 기존 CLI는 호환 경로로 연결합니다. 이 문서는 디렉토리 이관 전에 검토할 설계안입니다.

## 디렉토리

```text
safe-rl-bench/
├── pyproject.toml
├── src/safe_racing/
│   ├── protocols.py
│   ├── envs/
│   │   ├── scared.py
│   │   ├── f1tenth/
│   │   │   ├── racing/
│   │   │   ├── dark_racecar.py
│   │   │   └── continuous_lap.py
│   │   └── crax/
│   │       ├── tasks.py
│   │       ├── dark/
│   │       └── velocity.py
│   ├── learners/
│   │   ├── ppo/
│   │   ├── scared/
│   │   └── auxiliary/
│   ├── domain_randomization/
│   ├── imitation/
│   │   ├── bc.py
│   │   ├── asteroid.py
│   │   ├── safe_ad.py
│   │   └── interaction.py
│   ├── context/
│   │   ├── encoder.py
│   │   ├── normalization.py
│   │   ├── regularization.py
│   │   └── estimators/
│   ├── flow/
│   ├── inference/
│   │   ├── evidence/
│   │   ├── posterior.py
│   │   ├── pool.py
│   │   ├── scoring.py
│   │   ├── selection.py
│   │   └── guidance/
│   ├── controllers/
│   ├── pipelines/
│   ├── runtime/
│   ├── evaluation/
│   ├── deployment/
│   └── assets/
├── configs/
│   ├── environments/
│   ├── learners/
│   ├── domain_randomization/
│   ├── imitation/
│   ├── context/
│   ├── inference/
│   ├── evaluation/
│   └── recipes/
│       ├── f1tenth/
│       └── crax/
├── tools/
├── experiments/
│   ├── research/
│   │   ├── darkpoint_particles/
│   │   └── darkpoint_adjoint/
│   └── archive_index.yaml
├── tests/
├── deploy/ros1/
├── third_party/
└── docs/
```

## 기존 구현의 위치

| 위치 | 옮길 코드와 책임 |
| --- | --- |
| `envs/scared.py` | SCARED SafePoint·SafeCar Goal1의 CRAX MJX 환경. 원본 Safety-Gymnasium 차량 모델, 숨은 배치, cost budget 및 Teacher context를 사용합니다. |
| `envs/f1tenth/` | 현재 `env/`의 차량·트랙 모델과 factory, `dark_racecar.py`, `continuous_icrl.py`. 연속 주행은 랩 경계를 측정에 사용하고 차량과 history를 이어갑니다. |
| `envs/crax/` | DarkPoint·DarkAnt·SafeVelocity와 논문 호환 태스크 factory. `crax_icrl_tasks.py`, `crax_scared_tasks.py`, `dark_icrl_protocol.py`, `velocity_trial.py`에 있는 task 이름, 숨은 변수, split, reset 규칙을 가져옵니다. 고정 태스크를 한 에피소드로 푸는 `native_dark_pomdp.py`도 포함합니다. |
| `learners/ppo/` | `rl/`의 PPO·PPO-Lag·CRPO, `velocity_ppo.py`, `belief_ppo.py`, `native_posterior_ppo.py`. PPO 계열의 GAE·cost 집계·Lagrange 업데이트와 Teacher의 V/Q·n-step 타깃은 이 계열에서 관리합니다. |
| `learners/scared/` | `scared_model.py`, `scared_learner.py`, `joint_scared.py`의 JAX SCARED와 replay 업데이트, explicit latent 공동학습, Teacher KL. PyTorch AMAGO/SCARED 원본 비교 경로는 별도 실행 진입점과 upstream 버전으로 재현합니다. |
| `learners/auxiliary/` | 기존 `adaptation/fit_critic.py`의 관측 기반 collision Q ensemble 학습. 이 모델을 사용했던 레시피에서 해당 체크포인트를 명시적으로 불러옵니다. |
| `domain_randomization/` | `samplers/`의 UDR, Reward·Cost GMMVI, budget dual, history batch, 안정화와 GMMVI core. 훈련 도메인 파라미터와 rollout reward·cost 집계가 환경과 sampler의 연결점입니다. 현재 DR 연결과 기본 preset을 그대로 재현합니다. |
| `imitation/` | 일반 BC, ASTEROID takeover와 시연 처리, Safe AD의 PyTorch Transformer, interaction predictor의 지도 손실. `explicit_icrl.py`와 관련 `tools/`의 데모 수집은 `pipelines/`가 조합합니다. |
| `context/` | F1 RMA와 CRAX의 Teacher encoder, 물리 context·차량 응답 정규화, MMD·SIGReg·β-VAE 및 SimNorm. history MLP·CNN·Transformer와 deterministic·Gaussian·FM 추정기를 연결합니다. FM의 물리 파라미터 `theta` 타깃과 동결 Teacher encoder의 `z` 타깃을 각 레시피에 기록합니다. |
| `flow/` | 기존 vector field, Euler·Heun 적분, adjoint 계산처럼 추정기와 guidance가 함께 쓰는 수치 연산. |
| `inference/` | `latent_dynamics.py`, `native_public_dynamics.py`, `native_interaction_evidence.py`의 dynamics·관측 모델, `likelihood_context.py`의 feasible interval과 importance weighting, F1의 스텝 간 pool과 DarkPoint의 에피소드 간 pool, V/Q·dynamics 점수와 후보 선택. Lean AM과 classifier guidance의 연결점도 이곳에 둡니다. |
| `controllers/` | `mppi.py`의 원형 주행과 `dark_racecar_expert.py`의 privileged 경로 planner. |
| `runtime/`, `evaluation/` | JAX rollout, RNG, checkpoint, artifact 검증과 로깅은 runtime에서 재사용합니다. ID·OOD 태스크 매칭, 에피소드와 누적 지표, 동일 상태 후보 행동 비교는 evaluation에 둡니다. |
| `pipelines/` | Teacher 학습 → 시연 수집과 데이터 split → Student 학습 → 선택적 FM tilt·guidance → 평가를 레시피로 조합합니다. 기존에 실행 가능한 offline distillation과 online PPO-Lag·SCARED 경로를 각각 연결합니다. |
| `deployment/`, `deploy/ros1/` | Portable racecar bundle, 이전 버전 loader, ONNX export와 ROS1 노드. Vehicle asset과 배포용 라이선스 사본 경로를 함께 추적합니다. |
| `experiments/` | DarkPoint ESS/resampling·MH와 AS·RAM 실험의 실행 코드 및 재현 manifest. 예전 DR 제약 실험과 CLF/CBF는 보관 위치를 index에서 찾을 수 있도록 연결합니다. BAM과 CFG는 향후 추가할 guidance 옵션입니다. |

## 점수와 의존성

- Teacher의 입력에는 실제 goal·obstacle·물리 파라미터 등 태스크가 제공하는 privileged context `c`가 포함됩니다. 레시피에 따라 `c`를 직접 사용하거나 `E(c)`로 인코딩합니다. Student actor는 공개 관측과 추정한 context 또는 history 표현을 사용합니다. 추정기가 보는 history는 F1 RMA의 관측·행동 쌍, ICRL의 보상·비용을 포함한 전이처럼 레시피별로 정의합니다. 비대칭 PPO의 privileged critic 입력은 학습 단계가 제공합니다.
- `inference/evidence/`는 관측된 전이나 contact를 입력으로 받습니다. Dynamics 점수는 완료된 전이의 정규화된 예측 제곱오차입니다. Likelihood 경로는 관측된 cost 또는 contact의 log likelihood를 계산합니다. `posterior.py`가 이 관측 증거로 가설의 가중치를 갱신하고, `pool.py`가 후보의 수명과 교체 시점을 관리합니다.
- `inference/scoring.py`는 레시피에서 지정한 Teacher의 cost V/Q 또는 관측 기반 cost ensemble을 읽습니다. 후보 행동 `a`와 평가할 도메인 가설 `z_world`를 각각 전달하는 Q 경로는 두 입력을 유지합니다. Head 집계(min·mean), 후보 선택(argmin·median·argmax), tilt의 부호와 역온도를 명시합니다.
- `protocols.py`는 관측·전이·태스크의 공통 자료형을 둡니다. `pipelines/`가 환경과 learner를 조합합니다. PPO가 사용하는 JAX unroll과 상태 유지 함수는 `runtime/`에서 가져옵니다. 같은 상태에서 다른 행동을 재생하는 진단은 평가 단계가 호출합니다. FM 추정기와 guidance는 수치 코드를 `flow/`에서 사용합니다.
- `evaluation/`은 레시피에 선언된 `K`, horizon, budget, history 유지 규칙을 읽습니다. 각 ID·OOD 평가에서 방법 간 seed와 task를 맞추고 태스크별 에피소드 return, cost, budget과 위반 여부를 저장합니다. 에피소드마다 원래 budget을 적용합니다. 에피소드별·누적 Return과 Cost, 누적 평균 cost, 누적 에피소드 위반율을 계산합니다. 한 번이라도 위반한 태스크의 비율은 별도 지표입니다.

## 이관과 검증

1. 현재 워킹트리에서 이관할 코드, 테스트, preset, asset을 확인합니다. Git 미추적 구현과 `tools/patches/`의 SCARED 비교 패치를 포함합니다. 새 작업 트리에 소스를 구성하고, 실행 중인 작업은 현 경로에서 계속 진행합니다. 기존 checkpoint·로그·데이터는 경로와 해시가 기록된 manifest로 참조합니다.
2. `safe_racing.train`, `safe_racing.rma.student`, `safe_racing.adaptation.cli`, `safe_racing.export` 진입점과 기존에 문서화된 `tools/` 실행 명령을 새 구현에 연결합니다. AMAGO/SCARED 원본 비교의 commit과 적용 패치를 `third_party/`에 기록합니다. 기존 YAML의 `extends`, 공개 설정 키와 체크포인트 읽기 규약을 유지합니다.
3. 폴더 이관부터 검증하고, 수치·학습 설정 변경은 별도 변경으로 다룹니다. 기존 테스트와 고정 seed 소형 실행에서 동일 초기 관측·선택 행동·rollout reward/cost, 체크포인트 resume, bundle reload를 비교합니다. CRAX 비교 레시피의 split, paired budget, `K`, horizon과 history 유지 규칙을 확인합니다.
