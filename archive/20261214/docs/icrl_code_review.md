# ICRL Python 리뷰 가이드

[DarkPoint 일반형과 멀티모달의 Python 호출 순서, W&B 그룹, 원자료 검증 방법](darkpoint_pipeline_review.md)

## 실행 코드를 먼저 식별한다

1. 학습 명령의 작업 디렉토리, Python 실행 파일, PYTHONPATH, 설정 파일, arm, seed를 확인한다. 같은 Git HEAD라도 워크트리와 실험별 스냅숏의 미커밋 파일이 다를 수 있다.
2. 실제로 import한 모듈의 `__file__`과 학습 산출물의 SHA-256을 기록한다. 실행 중인 학습 코드, 보관한 결과, 개발 중인 코드를 구분한다.
3. 새 구현은 `icrl_bench` 아래에 둔다. 이전 `safe_racing` 이름은 호환용이다. 기존 체크포인트, config의 과거 파일명, 외부 실행 스냅숏은 수정하지 않는다.

## Python 호출 경로

|검토 구간|XLand · 일반 ICRL|DarkPoint · 예산 제약 ICRL|
|---|---|---|
|과제 정의|[RuleSet 로딩](../src/icrl_bench/envs/xland.py)|[환경과 시나리오](../src/icrl_bench/envs/crax/scenarios.py)|
|수집과 이력|[current, summary, runner](../src/icrl_bench/pipelines/xland.py)|[Protocol.frame, feedback, evidence_update](../src/icrl_bench/pipelines/crax_posterior.py)|
|표현 학습|[History, Head, draw](../src/icrl_bench/imitation/xland_posterior.py)|[Teacher](../src/icrl_bench/context/native_latent_teacher.py), [adapter_update](../src/icrl_bench/context/estimators/posterior.py)|
|후보 처리|[code, readout, objective](../src/icrl_bench/learners/ppo/xland_joint.py)|[make_sampler](../src/icrl_bench/pipelines/paired_readout.py), [make_collector](../src/icrl_bench/pipelines/fm_collector.py)|
|학습 진입점|[train_xland_joint.py](../tools/train_xland_joint.py)|[run_paired_darkpoint.py](../tools/run_paired_darkpoint.py) → [run](../tools/run_crax_scared_latent_ablation.py) → [train](../tools/run_crax_fm_scared_tilt.py)|
|업데이트|[PPO](../src/icrl_bench/learners/ppo/xland.py)|[replay_batch, _encode, td_targets, episode_excess, learner_step](../src/icrl_bench/learners/scared/learner.py)|
|평가|[report_xland_posterior.py](../tools/report_xland_posterior.py)|[paired_darkpoint.py](../src/icrl_bench/evaluation/paired_darkpoint.py)|

## 변경마다 확인할 항목

- **이력**. 시점 t에는 현재 공개 관측과 직전까지 완료한 전이를 사용한다. 미래 보상, 비용, padding, 숨은 목표를 바꾸어도 현재 Student 출력이 유지되는지 확인한다. 내부 에피소드 reset과 과제 종료를 분리한다.
- **입력 경로**. actor, critic, target, replay에서 실제 입력을 대조한다. DarkPoint explicit 경로의 입력은 공개 상태 26개와 선택한 z다. history 경로는 64차원 이력 표현과 추가 코드다. XLand는 공개 시야와 목표 정보가 별도로 들어간다. hidden rules는 감독에만 사용한다.
- **분포와 선택**. Teacher 인코딩, train split 정규화, 잡음, 적분, 복원, 후보 선택을 각각 추적한다. 같은 후보에 대한 latent 평균, 균일 추출, 행동 분포 평균을 구분한다. 후보 축과 시간 축을 확인한다.
- **최적화**. 동결된 매개변수와 optimizer에 실제 포함된 매개변수를 명시한다. joint PPO는 수집 시 조건으로 log probability를 재계산해야 한다. SCARED는 비용 TD의 reset과 보상 TD의 terminal, 비용 초과 집계와 dual 부호를 확인한다.
- **평가**. 시드, ID/OOD, 과제 ID, K, H, 이력 유지, 유효 전이 수를 확인한다. 각 방법에 같은 평가 과제를 사용한다. 에피소드별 값과 누적값을 나누고, 예산이 없으면 비용과 위반을 NA로 둔다. 예산은 매 에피소드 독립 적용한다.
- **회귀**. 구조 변경은 같은 입력·난수·파라미터에서 이전 출력과 비교한다. 알고리즘 변경 시에는 어떤 출력이 왜 달라져야 하는지 테스트에 적는다.

## 검토 결과 형식

변경 파일과 함수 → 수식 또는 입력·출력 shape → 공개 정보와 학습 신호의 경계 → 확인한 테스트와 차이 → 남은 위험 → 재학습 필요 여부 순으로 남긴다. 비교 결과는 전체 학습 확인과 단위 테스트, 짧은 rollout 확인을 구분한다.
