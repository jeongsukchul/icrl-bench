# ICRL Bench · DarkPoint

같은 관측 이력에서 어떤 latent 후보를 만들고, 그중 무엇을 정책에 전달할지 비교한다.
아래 두 실험은 학습 대상이 다르므로 결과도 따로 본다.

| 실험 | 첫 번째로 열 파일 | 두 번째로 열 파일 | 무엇이 바뀌나 |
|---|---|---|---|
| DarkPoint | [run_paired_darkpoint.py](tools/run_paired_darkpoint.py) | [fm_collector.py](src/icrl_bench/pipelines/fm_collector.py) | 추정기와 후보 선택 규칙에 따라 SCARED Student를 각각 학습 |
| DarkPoint-Multimodal | [run_multimodality.py](tools/run_multimodality.py) | [controlled.py](src/icrl_bench/pipelines/controlled.py) | 정책을 고정하고 공개 목표 후보가 1·2·4개일 때 추정기 비교 |

## 코드 리뷰 순서

1. [matched.yaml](configs/studies/darkpoint/matched.yaml)에서 같은 추정기의 `mean`과 `sample`을 고른다. 일반형의 `main → run_student`에서 공통 Teacher, 전이 예산, 정책 입력을 확인한다.
2. `fm_collector.py`에서 `make_posterior → make_sampler → make_collector`를 읽는다. 후보 모양은 `[환경, 후보, latent 차원]`이다. [read_candidates](src/icrl_bench/inference/readout.py)가 후보 축을 줄인다.
3. [train](tools/run_crax_fm_scared_tilt.py)에서 수집과 replay를, [learner_step](src/icrl_bench/learners/scared/learner.py)에서 정책·critic·dual 업데이트를 확인한다. 일반형의 기본 실험에서는 추정기를 고정한다.
4. [darkpoint_study.py](src/icrl_bench/pipelines/darkpoint_study.py)에서 `matched_signature → curve → report`를 읽는다. ID와 OOD를 분리하고 과제별 20개 에피소드의 Return, Cost, 위반율을 확인한다.

멀티모달만 검토할 때는 표의 두 번째 행에서 시작한다. `controlled.py`의 `train → propose → update_mask → make_run`에서 참 목표가 공개 관측으로 섞이지 않는지 확인한다.

## 학습 없이 확인

이 서버에서 별도 터미널을 열어 아래 명령을 실행한다. 해당 셸은 CPU만 사용한다. `plan`은 기존 준비 자료와 실험별 전이 예산을 검사한다.

```bash
cd ~/sukchul/icrl-bench
export PATH="$HOME/miniconda3/envs/f1/bin:$PATH"
export CRAX_ROOT="$PWD/../gym-f1/runs/CRAX_MULTITASK_20M_20261208/code/vendor"
export SOURCE="$PWD/../gym-f1/runs/CRAX_DARKPOINT_SCARED_FM_SCRATCH_20261212/preparation"
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT:$PWD/build/deps"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
python tools/run_paired_darkpoint.py plan --config configs/studies/darkpoint/matched.yaml \
  --source "$SOURCE" --output build/check/plan
python -m pytest -q -p no:cacheprovider
```

실험 실행과 검증 절차는 [일반형](docs/paired_darkpoint.md), [멀티모달](docs/experiment_c.md), [상세 리뷰 가이드](docs/darkpoint_pipeline_review.md)에 있다. [W&B](docs/live_wandb.md)와 [오프라인 결과](docs/offline.md)는 같은 과제별 기록을 사용한다.

[과거 코드 보관함](archive/README.md)에는 F1TENTH·ROS, XLand, 이전 CRAX 실행기와 정리 전 의존성 설정이 있다.

[SCARED 학습 가속 옵션과 검증 기준](docs/scared_speed.md)
