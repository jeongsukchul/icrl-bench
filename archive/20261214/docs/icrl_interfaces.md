# ICRL 공통 인터페이스

DarkPoint와 XLand가 공유하는 Python 타입은 [TrialSpec](../src/icrl_bench/tasks.py), [LatentSpec](../src/icrl_bench/inference/spec.py), [RunRecord](../src/icrl_bench/tracking/records.py)다. 평가에는 [adaptation_curve](../src/icrl_bench/evaluation/episode_metrics.py)를 쓴다. 아래의 모델 함수명은 두 구현을 비교하기 위한 **설계 표기**다. 실제 호출은 각 링크와 [리뷰 가이드](icrl_code_review.md)에서 확인할 수 있다.

## 같은 정책 학습 조건에서 posterior와 readout 바꾸기

후보 생성기는 `[B,N,D]`를 반환한다. 공통 함수 [read_candidates](../src/icrl_bench/inference/readout.py)는 같은 후보를 받아 `(선택한 코드, ESS)`를 반환한다. `sample`은 각 과제에서 균일하게 하나를 뽑는다. `mean`은 후보 축을 평균한다. N=16이면 두 조건 모두 16개를 생성한다. 두 조건의 정책이 서로 다른 행동을 할 수 있으므로 학습 궤적 자체가 같다는 보장은 없다.

```python
from icrl_bench.inference.spec import LatentSpec
from icrl_bench.inference.readout import read_candidates

spec = LatentSpec("fm", "mean", particles=16)
z, ess = read_candidates(candidates, spec, selection_key)
```

|구분|DarkPoint|XLand|
|---|---|---|
|정책 학습|SCARED, 동결 추정기|PPO, 이력 인코더와 posterior 공동 학습|
|실험 조건|Gaussian, GMM, FM × sample, mean|Gaussian, FM × sample, mean|
|정책 입력|공개 상태 + z₃₂|공개 시야·목표 + z₆₄|
|후보 생성|대칭 잡음 16개, FM Euler 16회|과제별 키에서 16개 생성, FM Euler 32회|
|집계 좌표|Teacher 좌표 복원 및 clip 후 선택, 정책용 표준화|후보별 tanh 후 선택|
|갱신|에피소드 시작과 8스텝 간격|81스텝 구간 시작|

각 열 안에서 비교한다. 위 조건에는 학습 가능한 set 집계, history 우회 연결, 비용 tilt가 들어가지 않는다. XLand의 기존 `fm_mix16`은 단일 표본으로 학습한 모델에서 **평가 시 행동 확률**을 평균하는 별도 조건이다. XLand의 GMM은 PPO가 뽑은 성분의 로그 확률까지 재사용하므로 기존 한 표본 경로에 유지했다.

### DarkPoint

[matched.yaml](../configs/studies/darkpoint/matched.yaml)의 `matched: true`로 명시적 코드 하나만 받는 정책을 고정한다. [make_posterior](../src/icrl_bench/pipelines/paired_readout.py)가 후보를 만들고 make_sampler가 선택 결과를 replay 형식으로 변환한다. 준비 방법은 [paired 가이드](paired_darkpoint.md)를 따른다. 아래 명령은 단계별 예시다. SOURCE에 동결 Teacher, archive, FM을 준비하고 각 단계에 동일한 설정을 사용한다.

```bash
cfg=configs/studies/darkpoint/matched.yaml
out=runs/darkpoint_matched
python tools/run_paired_darkpoint.py plan --config "$cfg" --source "$SOURCE" --output "$out"
python tools/run_paired_darkpoint.py prepare --config "$cfg" --source "$SOURCE" --output "$out"
python tools/run_paired_darkpoint.py train --config "$cfg" --source "$SOURCE" --output "$out" --arm gaussian_mean --seed 42
# 여섯 조건의 세 시드를 모두 완료한 뒤에 실행
python tools/run_paired_darkpoint.py report --output "$out"
```

최종 보고 시 동일 posterior의 checkpoint 해시와 전체 arm의 학습 설정, 평가 시나리오를 대조한다.

### XLand

[XLAND_MATCHED](../src/icrl_bench/inference/spec.py)에 등록한 `gaussian_sample16`, `gaussian_mean16`, `fm_sample16`, `fm_mean16`을 학습과 평가에서 같은 이름으로 사용한다. [학습 코드](../src/icrl_bench/learners/ppo/xland_joint.py)는 수집, bootstrap, PPO 업데이트에 동일한 생성·선택 절차를 적용한다. minibatch를 재배열해도 표본별 key를 저장하므로 같은 파라미터에서 같은 z를 복원한다. CLI의 `--posterior`는 감독 손실의 가중치다. 모델 종류는 `--arm`으로 선택한다.

```bash
python tools/train_xland_joint.py --arm fm_mean16 --seed 42
python tools/eval_xland_joint.py --arm fm_mean16 --seed 42
# 네 조건의 세 시드를 모두 완료한 뒤에 실행
python tools/report_xland_joint.py --matched
```

결과는 `runs/xland_joint/matched/`에 쓴다. 중간 실험은 [로컬 대시보드](offline.md)를 갱신해서 확인한다. 위 명령은 기본 자동 대기열에 추가되지 않는다.

## 1. 과제와 관측

한 trial에서 같은 숨은 과제 하나를 최대 K개 에피소드 동안 유지한다. B는 병렬 과제 수, L은 이력 길이, N은 후보 수, D는 latent 차원이다.

|항목|DarkPoint|XLand|
|---|---|---|
|TrialSpec|K=20, H=75, 예산 있음|K=20, H=243, 예산 없음|
|공개 정보|물리 관측, 남은 예산, 초기 예산, 시간|시야와 공개 목표|
|비공개 감독 정보|목표 1개와 위험 위치 8개|숨은 규칙|
|이력|[Protocol.frame과 feedback](../src/icrl_bench/pipelines/crax_posterior.py)|[구간별 토큰과 마스크](../src/icrl_bench/pipelines/xland.py)|

행동 시점 t에는 현재 공개 관측과 t−1까지 완료된 전이만 허용한다. DarkPoint는 직전 보상, 비용, 종료 여부, 위치와 행동을 전달한다. 내부 에피소드 종료에서 상태와 예산을 초기화하고 이력을 보존한다. trial이 끝나면 이력도 비운다. XLand의 reset 대조군은 매 에피소드 시작 시 이력을 비운다.

## 2. 모델 경계

아래는 shape와 정보의 흐름을 나타내는 의사 코드다. 매개변수와 JAX 상태는 생략했다.

```python
target_z = teacher.encode(private)             # [B,D], 감독용
memory = history.encode(public_tokens, valid)  # [B,F] 또는 [B,L,F]와 mask
loss = posterior.loss(memory, target_z, key)   # 감독을 쓰는 조건에서만
codes = posterior.draw(memory, key, N)         # [B,N,D]
z = readout(codes, public, selection_key)      # 보통 [B,D]
action = policy(public, z, action_key)
```

- Teacher를 동결하는 경우 target_z로부터 Teacher로 gradient를 보내지 않는다. Student 추론에는 private를 넘기지 않는다.
- 점 추정은 한 벡터를 낸다. Gaussian은 평균과 분산으로 표본을 만들고, FM은 잡음에서 시작해 조건부 속도를 적분한다. 토큰을 직접 참조하는 FM을 추가하려면 memory에 tokens와 valid를 유지하고 후보 출력 shape를 맞춘다.
- [DarkPoint의 실제 선택기](../src/icrl_bench/pipelines/paired_readout.py)는 후보 생성기와 공통 readout을 조합한다. matched 설정에서는 N=16, D=32, FM Euler 16회다. sample은 후보 하나를 균일 추출하고 mean은 후보 축만 평균한다. tilt는 공개 정보와 각 후보의 Teacher 비용 V로 softmax(V / T)를 계산해 하나를 뽑는다. set은 후보 전체를 펼쳐 전달하고 [별도 모듈](../src/icrl_bench/learners/scared/belief.py)에서 집계한다.
- [DarkPoint collector](../src/icrl_bench/pipelines/fm_collector.py)는 설정에 따라 선택 코드를 8스텝까지 유지한다. explicit 조건은 공개 입력 26차원과 z 32차원을 쓴다. history+z 조건은 이력 표현 64차원과 z 32차원을 쓴다. posterior 종류와 정책의 이력 접근 여부는 별개 실험 변수다.
- [XLand joint](../src/icrl_bench/learners/ppo/xland_joint.py)의 code는 이력 토큰 [B,60,540]에서 해당 구간의 표현을 꺼낸다. 일반 조건의 코드 폭은 64다. skip은 h와 z를 연결한다. fm_mix16은 [평가 시 행동 확률을 평균](../tools/eval_xland_joint.py)한다. latent 평균과 구분한다.

## 3. 수집과 학습

|변경 대상|검토할 함수|불변 조건|
|---|---|---|
|DarkPoint SCARED|[replay, _encode, td_targets](../src/icrl_bench/learners/scared/learner.py)|수집과 replay의 공개 입력 및 코드가 일치한다. 보상 bootstrap은 terminal, 비용 bootstrap은 reset으로 끊는다.|
|XLand joint PPO|[code, readout, objective](../src/icrl_bench/learners/ppo/xland_joint.py)|수집 시 사용한 key와 GMM 성분을 재사용한다. padding은 손실에서 제외한다. posterior와 interaction predictor 손실 가중치를 기록한다.|

## 4. 평가와 기록

훈련 시드와 ID/OOD를 나누고 returns[B,K], 선택적으로 costs[B,K]와 budgets[B]를 전달한다. 에피소드마다 cost > budget을 판정한다. k까지의 에피소드 위반율과 k까지 한 번이라도 위반한 과제 비율은 다르다.

```python
from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.tracking.records import record, episodes

curve = adaptation_curve([[0, 1], [1, 0]])
run = record("demo", "fm", 42, "runs/demo/fm/42", {})
run["config"].update(K=2, H=75, eval_seed=7, history_retained=True)
episodes(run, "ID", [[0, 1], [1, 0]], costs=[[1, 2], [2, 0]], budgets=[1, 1])
```

RunRecord는 study, method, seed, source, config, axes, series를 갖는다. axes["ID"]는 episode이고 series["ID"]의 각 행은 x=k와 여러 지표다. 학습과 체크포인트 평가는 별도의 그룹으로 기록한다. 새로운 과제는 [collect](../src/icrl_bench/tracking/records.py)에 결과를 RunRecord로 읽는 함수를 연결한다. 결과를 읽는 과정에서는 환경이나 체크포인트를 로드하지 않는다. [오프라인 사용법](offline.md)
