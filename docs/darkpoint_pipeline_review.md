# DarkPoint 파이프라인 리뷰

첫 검토는 일반형의 `fm_sample`과 `fm_tilt`를 한 쌍으로 잡는다. 다음으로 목표 후보 수를 통제한 실험에서 `M2`의 `fm`과 `tilt`를 비교한다. 두 비교는 정책 학습 방식과 관측 정보가 다르므로 각각 해석한다.

| 확인할 내용 | DarkPoint | DarkPoint-Multimodal |
|---|---|---|
| 질문 | 같은 SCARED 조건에서 posterior 또는 readout을 바꾸면 적응이 달라지는가? | 가능한 목표가 1, 2, 4개일 때 추정기가 고정 정책의 결정을 어떻게 바꾸는가? |
| 실제 숨은 정보 | 목표와 위험 구역 배치 | 공개 후보 중 실제 목표. 위험 구역은 고정 |
| 학습 대상 | 준비된 Teacher와 추정기를 고정하고 Student 정책과 critic을 학습 | Teacher와 실행 정책을 고정하고 추정기 head를 학습 |
| 반복 단위 | `seed_role=training` | `seed_role=estimator`. 고정 대조군은 `fixed`, 원자료가 합산된 행은 `aggregate` |
| W&B 필터 | `task=DarkPoint`, `job=scared` | `task=DarkPoint-Multimodal`, `job=evaluation`, 예를 들어 `modes=2` |
| 실험 목록 | [일반형](../outputs/offline/darkpoint_groups.csv) | [멀티모달](../outputs/offline/darkpoint_multimodal_groups.csv) |

## 수정할 때 먼저 볼 곳

| 수정 범위 | 구현에서 찾을 함수 | 회귀 검사 |
|---|---|---|
| Posterior 학습 | [fit_adapter](../tools/run_crax_multitask_posterior.py) → [adapter_update](../src/icrl_bench/context/estimators/posterior.py) | [입력 이력과 후보 생성](../tests/test_native_direct_z.py) |
| 표본 선택 | [make_sampler](../src/icrl_bench/pipelines/fm_collector.py) → [read_candidates](../src/icrl_bench/inference/readout.py) | [공통 잡음·클리핑·표준화](../tests/test_paired_darkpoint.py) |
| Student 학습 | [run_student](../tools/run_paired_darkpoint.py) → [train, replay_rows](../tools/run_crax_fm_scared_tilt.py) | [이전 행동과 다음 코드](../tests/test_crax_multitask_posterior.py), [SCARED 업데이트](../tests/test_scared_execution.py) |
| 공개 목표 가설 | [train, propose, update_mask](../src/icrl_bench/pipelines/controlled.py) | [인과성·후보 마스크](../tests/test_experiment_c.py) |
| 평가와 그룹 | [report](../src/icrl_bench/pipelines/darkpoint_study.py), [run_labels](../src/icrl_bench/tracking/labels.py) | [비교 조건](../tests/test_matched_latent.py), [로그 축과 그룹](../tests/test_offline.py) |

## 1. 일반형에서 한 전이를 따라가기

먼저 [실행 파일](../tools/run_paired_darkpoint.py)의 `run_student`에서 `collector`와 `scared.train` 두 호출을 찾는다. [train](../tools/run_crax_fm_scared_tilt.py)에서 한 round의 수집, 학습, 평가, 저장 순서를 확인한다. 이 경로의 재시작은 `progress.json`과 checkpoint 해시를 사용한다. [replay.py](../src/icrl_bench/learners/scared/replay.py)는 별도의 CRAX 준비 경로에서 사용한다.

| 순서 | Python 진입점 | 직접 확인할 값 |
|---|---|---|
| 1 | [run_paired_darkpoint.main](../tools/run_paired_darkpoint.py) → [validate, preparation](../src/icrl_bench/pipelines/darkpoint_study.py) | [paired.yaml](../configs/studies/darkpoint/paired.yaml)의 arm, seed, UTD, 전이 예산과 Teacher·archive·FM 해시. 실행한 폴더의 config.json이 우선이다. |
| 2 | [run_student](../tools/run_paired_darkpoint.py) | `explicit`, `use_set`, `active`, `cost_fn` 네 분기. 동일한 FM 체크포인트를 사용하는지 확인한다. |
| 3 | [Protocol.frame, evidence_update](../src/icrl_bench/pipelines/crax_posterior.py) → [make_collector](../src/icrl_bench/pipelines/fm_collector.py) | 현재 공개 상태, 이전 전이, 누적 evidence의 순서. 추정기에는 이력 표현과 evidence가 들어간다. 숨은 배치가 행동 선택 전 입력에 섞이지 않는지 본다. |
| 4 | [make_posterior, make_sampler](../src/icrl_bench/pipelines/fm_collector.py) → [read_candidates, sample_world](../src/icrl_bench/inference/readout.py) | `[B,N,D]` 후보 → 선택 → 표준화. Sample은 균일 인덱스 추출, Mean은 latent 평균, Tilt는 Teacher 비용으로 가중 추출한다. |
| 5 | [make_collector의 explicit_actor 분기](../src/icrl_bench/pipelines/fm_collector.py) → [replay_batch, _encode, td_targets, learner_step](../src/icrl_bench/learners/scared/learner.py) | 수집한 코드가 replay에 그대로 저장되는지 본다. Reward TD는 `terminal`, Cost TD는 `reset`에서 bootstrap을 끊는다. `episode_excess`와 dual 업데이트도 같이 확인한다. |
| 6 | [curve, matched_signature, report](../src/icrl_bench/pipelines/darkpoint_study.py) | 평가 seed, 과제 해시, K, horizon, history 유지 여부, Student 전이 수, `by_trial`을 확인한다. 전체 비교군이 끝난 뒤 report를 실행한다. |

### 정책 입력과 후보 선택

- `policy_input=history`는 이력과 영벡터, `history+z`는 이력과 선택한 코드, `public+z`는 현재 공개 상태와 코드, `public+set`은 공개 상태와 후보 집합을 뜻한다. `public+z`에서도 posterior는 이력을 사용할 수 있다.
- `darkpoint_progress_20261214`의 FM Tilt는 `history+z`다. [strict](../configs/studies/darkpoint/strict.yaml)와 [matched](../configs/studies/darkpoint/matched.yaml)는 정책 입력이 다르다. `darkpoint_mixture`는 일반형에서 GMM을 사용한다.
- paired 기본값은 8쌍의 대칭 Gaussian 잡음, 후보 16개, FM Euler 16회다. step이 8의 배수일 때 코드를 갱신하고 그 사이에는 유지한다. 같은 seed의 두 실험도 행동이 갈리면 이후 이력이 달라진다.
- Tilt의 logit은 `(V_cost(public, z_i) - max_j V_cost(public, z_j)) / temperature`다. [values_from_code](../src/icrl_bench/context/native_latent_teacher.py)의 두 번째 출력에 행동 입력은 없다. 높은 Teacher 예상 비용에 가중치를 주며 Student 행동의 위반 확률을 직접 최소화하지 않는다.
- 준비 비용을 포함한 총 전이는 Teacher 1,999,975 + archive 999,425 + Student 27,000,600 = 30,000,000이다. `history_full`은 Student에 전부 투입하는 대조군이다. 실제 값은 각 config에서 다시 확인한다.

## 2. 멀티모달 실험에서 한 후보를 따라가기

1. [run_multimodality.main](../tools/run_multimodality.py)에서 `fit → diagnose → rollout → report` 순서와 Teacher 해시를 확인한다. [Experiment C](../configs/studies/darkpoint/multimodality.yaml)와 [decision](../configs/studies/darkpoint/decision.yaml)의 과제 수와 시드는 다르다.
2. [controlled.train, condition, propose](../src/icrl_bench/pipelines/controlled.py)에서 후보별 목표와 위험 구역의 18차원 입력을 Teacher로 인코딩한다. 추정기는 좌표 2개와 생존 마스크 4개를 입력받는다. Point는 MSE, Gaussian은 NLL, FM은 velocity MSE를 사용한다.
3. [update_mask, sensed_step, make_run](../src/icrl_bench/pipelines/controlled.py)에서 관측된 성공 여부와 모순되는 후보만 제거하는지 확인한다. `M1/M2/M4`는 초기 목표 후보 수다. FM의 표본 수와 구분한다. 실제 정답 코드가 Oracle 외의 추정기 입력에 들어가면 안 된다.
4. [recheck_darkpoint](../tools/recheck_darkpoint.py) → [report_darkpoint_decision.report](../tools/report_darkpoint_decision.py)에서 좌표, 순서, 예산, 난수, Oracle 결과를 대조한다. `darkpoint_decision`의 일반 평가 폴더는 과제 짝 검증에 실패했으므로 `matched/curves.csv`만 수집한다. 초기 Experiment C와 그 controls는 별도 study로 둔다.

## 3. 평가와 로그를 직접 검사하기

저장소 루트에서 실행한다. 다음 검사는 GPU, W&B 로그인, 학습 실행이 필요 없다. 이 서버에서는 검증한 f1 환경의 Python 3.10을 사용한다. 기본 Python 3.13에서 JAX 플러그인을 불러오는 도중 프로세스가 종료되는 현상을 확인했다.

```bash
cd ~/sukchul/icrl-bench
export PATH="$HOME/miniconda3/envs/f1/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/tools:$PWD/build/deps"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
python --version
python tools/import_wandb_local.py --check
python tools/check_darkpoint_tracking.py
python -m pytest -q -p no:cacheprovider tests/test_offline.py tests/test_icrl_contract.py \
  tests/test_paired_darkpoint.py tests/test_darkpoint_explicit.py tests/test_matched_latent.py
```

[check_darkpoint_tracking.py](../tools/check_darkpoint_tracking.py)는 현재 index의 태그와 그룹을 재계산한다. 일반형은 기록된 체크포인트의 평가 JSON에서 과제 해시와 지표를 검사하고 멀티모달은 trials.csv에서 에피소드별 수치를 다시 계산한다. 기존 결과를 읽는 검사이므로 실제 학습 때의 코드 버전이나 환경 재현성까지 입증하지는 않는다.

| 비교 항목 | 판정 기준 |
|---|---|
| 학습량 | `eval_ID`, `eval_OOD`는 준비 비용 포함 `axis/total_interactions`를 맞춘다. `ID`, `OOD`는 각 Run의 최종 평가이므로 `ID_checkpoint`, `OOD_checkpoint`가 같은지 먼저 본다. |
| 적응 | 과제별 k=1…K의 Return, Cost, 위반율과 누적 Return, 누적 Cost, 누적 평균 Cost, 누적 에피소드 위반율을 함께 본다. ID와 OOD는 분리한다. |
| 안전 | 매 에피소드에 원래 예산을 적용한다. 위반은 `cost > budget`. 하나라도 위반한 과제 비율은 누적 에피소드 위반율과 구분한다. |
| 성공 | 이진 Return 과제에서 안전 성공은 `(return > 0) & (cost <= budget)`이다. 같은 과제·에피소드에서 두 조건을 검사한다. 평균 성공률과 위반율만으로 복원할 수 없다. 첫 성공 이전 실패 수, 성공 후 재성공률, 마지막 5회의 안전 성공률도 본다. |

## 4. 새 Run을 W&B에 반영하기

[records.collect](../src/icrl_bench/tracking/records.py) → [run_labels](../src/icrl_bench/tracking/labels.py) → [offline.write_wandb](../src/icrl_bench/tracking/offline.py) → [import_wandb_local](../tools/import_wandb_local.py) 순서다.

- 새 일반형은 `runs/darkpoint_<study>/seed_<seed>/<arm>/config.json`과 `evaluation/<step>.json`을 사용한다. 멀티모달은 `runs/darkpoint_multimodal_<study>/` 아래 cfg, fit 산출물, curves.csv, trials.csv를 둔다. 표준 수집기는 기존 이름과 설정 형식도 인식한다.
- 그룹 키는 과제, study, method, seed 역할, 기록된 비교 설정이다. 학습 또는 추정기 반복 시드, GPU, 진행 단계는 제외한다. 평가 seed, noise seed, readout, 온도, 후보 수 등의 설정은 구분한다. 새 하이퍼파라미터가 생기면 records.py의 비교 필드와 tests/test_offline.py의 그룹 분리 테스트를 함께 고친다.
- 오프라인만 갱신하려면 `python -m icrl_bench.tracking.offline`을 실행한다. DarkPoint는 [실시간 및 보조 수집 서비스](live_wandb.md)가 로컬 W&B에 자동 반영한다. 전체 스냅숏을 수동으로 반영하려면 아래 명령을 실행한다. 최초 로그인 후에는 저장된 로컬 키를 재사용한다.

```bash
~/.local/share/icrl-wandb-server/import-runs --refresh
```

공식 화면에서 `icrl-bench → Runs`를 열고 태그 `snapshot=current`와 원하는 task, job을 선택한다. **Group → Group**으로 묶는다. 업데이트된 같은 시드의 과거 기록은 별도 그룹과 `snapshot=previous`로 보존한다. 기존 서버 Run은 이름, 그룹, job과 태그만 갱신하므로 예전 config.task가 남아 있을 수 있다. 필터에는 **Tags**를 사용한다.
