# ICRL Bench · 코드 이관 기록

[DarkPoint 비교 실험 설정과 실행 방법](paired_darkpoint.md)

[기존 설계안](refactor_layout_proposal.md)의 연구 코드부터 이관했다. 개발 브랜치는 `codex/safe-icrl-layout`이다. 패키지는 `icrl_bench`로 옮겼고 이전 이름은 호환 import에만 사용한다. [현재 코드 검토 가이드](icrl_code_review.md)를 참고한다. 기존 학습은 원래 경로의 고정 소스에서 계속 실행한다. 기존 Git HEAD에는 현행 구현 대부분이 포함되지 않아 워크트리 생성 후 현재 작업 디렉터리의 소스와 설정을 복사했다. 검토 중에는 이 트리에서 `git restore .`나 `git add -A`를 실행하면 복사한 구현을 잃거나 이전 프로젝트의 삭제 내역까지 섞일 수 있다.

## 연구 질문과 코드 경계

공개된 상호작용 이력에서 숨은 과제를 추론하고, 이 추론이 에피소드 간 적응에 주는 영향을 측정한다. 예산이 있는 과제에서는 비용과 위반율을 추가로 검증한다. 추정기와 행동 선택 규칙을 독립적으로 바꿔야 원인을 구분할 수 있다.

| 경로 (`src/icrl_bench/` 기준) | 역할 |
|---|---|
| `envs/xland.py`, `pipelines/xland.py` | XLand 규칙과 이력, 공개 관측 요약, 과제별 rollout |
| `envs/crax/`, `envs/scared.py` | DarkPoint, DarkAnt, Velocity, 공개 SCARED 시나리오, Goal 환경 |
| `envs/f1tenth/`, `env/`, `controllers/` | 연속 주행과 DarkRacecar, 차량 물리, MPPI |
| `learners/scared/` | 모델, replay 학습, 공동학습 |
| `learners/ppo/`, `rl/` | ICRL PPO 계열, 기존 F1 PPO-Lag와 CRPO |
| `context/native_latent_teacher.py`, `rma/` | privileged Teacher와 F1 물리 context |
| `context/estimators/` | frozen Teacher의 z를 예측하는 점 추정, Gaussian, FM, 학습 통계와 진단 |
| `imitation/` | 시연 학습, latent consistency, Point 미래 상호작용 예측 |
| `inference/evidence/` | 관측 전이, contact likelihood, feasible interval |
| `inference/readout.py` | 후보 평균, 균일 표본, Teacher cost 가중 표본 |
| `pipelines/crax_tasks.py`, `crax_posterior.py`, `fm_collector.py` | 과제·시나리오, 공개 이력과 reset, PPO/SCARED 수집 및 키 분배 |
| `evaluation/` | episode와 prefix 통계, SafeVelocity paired evaluation |
| `samplers/`, `flow/`, `adaptation/` | 훈련 DR 및 GMMVI, 수치 적분, 기존 F1 추론과 AM |
| `deployment/`, 저장소의 `deploy/ros1/` | 정책 번들 및 실차 배포 |

이전 Python 경로는 동일 모듈 객체를 반환한다. launch script는 `tools/`에 둔다. 원본 Safe AD, 오래된 PPO 실험, DR 설정, 배포 API를 유지한다. 일부 학습 루프는 여전히 실행 스크립트에 있다. 예전 설계안의 BAM, CFG, 공통 pool, 통합 실험 생성기는 이 단계에서 추가하지 않았다.

## 실험 구분

| 비교 | 실행 파일 | 해석 |
|---|---|---|
| Teacher → archive → adapters | `tools/run_crax_multitask_posterior.py` | 동일 공개 증거를 쓰는 점 추정 기준은 `rma_event`. `rma`는 추가 evidence가 없다. |
| 12M readout | `tools/run_crax_scared_latent_ablation.py` | 같은 head 폭에서 history, FM mean, FM sample을 비교한다. FM 평균과 단일 표본은 같은 사전학습 모델을 사용한다. |
| 30M tilt | `tools/run_crax_fm_scared_tilt.py` | vanilla와 joint 1×·2×를 비교한다. 30M은 전체 예산이며 joint의 Student 목표는 27,000,600이다. |
| Safe AD | `tools/run_crax_safe_ad.py` | 별도 시연과 학습 목적을 쓰므로 준비 비용을 포함해 비교한다. |

12M과 30M의 DarkPoint 설정은 K=20, horizon=75, 내부 reset 간 이력 유지, 평가 seed 2026121001, ID와 OOD 각각 32개다. `configs/studies/darkpoint/`는 복사 시점에 존재한 config와 관련 고정 소스의 해시 목록이다. 목록만으로 완료 여부를 판단할 수 없다. 학습 중인 checkpoint와 로그는 원래 runs에 유지한다.

### 선택 규칙

- `standardized_readout`은 고정된 대칭 잡음 16개로 얻은 후보에서 평균 또는 균일 표본을 취하고 archive 통계로 표준화한다.
- `sample_world`는 원래 z 좌표를 반환한다. 선택 확률은 $p_i=\operatorname{softmax}_i((V_C^T(o,z_i)-\max_j V_C^T(o,z_j))/\tau)$이다. 양의 온도에서 Teacher가 더 높은 비용을 예상한 가설이 더 자주 뽑힌다. 이 값은 Student 행동의 위반 확률을 직접 측정하지 않는다.
- 관측 likelihood, Teacher의 비용, Student의 실제 에피소드 위반을 각각 기록한다. 현재 수집기는 표본 생성 키, 선택 키, 행동 키, 8스텝 갱신, hold를 관리한다. 실제 간격과 입자 수는 실험별 인자다.
- 두 비교는 정규화, 잡음, 학습 방식과 예산이 다르다. 두 표를 합쳐 tilt의 인과 효과를 계산할 수 없다.

### 다음 검증 순서

1. 동일 Teacher, archive, 공개 증거, 정책 폭, 훈련 seed와 총비용으로 history, point, Gaussian, FM을 비교한다. 이미 구현된 각 head와 SCARED의 모든 조합을 실험한 상태는 아니다.
2. FM에서 평균, 균일 표본, 동일 평균·분산의 Gaussian, cost tilt를 비교한다. 후보 수, 갱신 간격, 정규화와 noise를 일치시킨다. 분포 표현과 단순 행동 변동의 효과를 분리한다.
3. 관측만으로 여러 배치가 가능한 구간과 추가 단서가 나온 구간을 나누고, 같은 평가 과제에서 위험 가설의 보존과 실제 위반 감소가 연결되는지 확인한다.
4. ID/OOD별 각 k의 Return·Cost·예산 위반율, 누적 Return·Cost·평균 Cost·누적 에피소드 위반율을 함께 보고한다. 하나라도 위반한 과제 비율은 별도로 표시한다.

## 로컬 검증

공유 Python 환경의 editable 설치를 바꾸지 않는다. CRAX가 필요한 경우 외부 CRAX 소스의 부모를 CRAX_ROOT로 지정한다. RUNS는 기존 저장소의 runs 절대경로다.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
python tools/verify_study_snapshot.py --runs "$RUNS" configs/studies/darkpoint/*.json
JAX_PLATFORMS=cpu python -m pytest -q tests/test_posterior_layout.py tests/test_crax_multitask_posterior.py tests/test_standalone.py
python tools/run_crax_fm_scared_tilt.py --help
python tools/check_darkpoint_rollout.py --before "$RUNS/.." \
  --source "$RUNS/CRAX_DARKPOINT_SCARED_FM_SCRATCH_20261212/preparation"
```

과거 실험의 설정·가중치가 필요한 실행은 해당 입력 경로를 별도로 지정한다. 검증된 외부 CRAX 경로는 `$RUNS/CRAX_MULTITASK_20M_20261208/code/vendor`다.
