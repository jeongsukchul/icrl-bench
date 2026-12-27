# E19·E20 · DarkPoint에서 공개 이력을 어떻게 쓰는가

[승인한 연구 설계](../../research/protocols/20261218_latent_next.md) · [실행 전 세부 등록](../../research/protocols/20261218_latent_run.md) · [결과 색인](../../runs/track_a_1215/latent_next/REPORTS.md)

E19는 Student의 회차 시작 표현에서 목표를 복원한다. E20은 동결 Goal Teacher의 회차당 코드 하나를 어떤 추정기에서 뽑을지 비교한다. 두 실험의 정책은 다르다. Teacher, Student, 추정기 가중치를 모두 동결했다.

## 환경 및 보존 범위

실행 시점의 모델, 환경, 데이터는 기존 로컬 저장소에 있다. 원 평가기와 연결하는 Python 경로는 device.sh에서 구성한다. 소스만 복사한 checkout에서는 원자료와 체크포인트를 별도로 연결해야 한다. 원 환경에는 NumPy, JAX, MJX 및 CRAX가 있고, 분석만 다시 할 때는 NumPy를 사용한다.

- config_next.py에 두 평가 시드, 분할별 stream, 산출물 위치가 있다. worlds.py는 CPU에서 원본 배치도를 대조한 후 레이아웃과 초기 키를 저장한다. 재검산은 기존 checks/worlds.json과 파일을 보존하고 사용한다.
- overlap.py는 위험 구역을 제외하고 목표 좌표만 비교한다. DP Teacher의 저장된 학습 과제도 검사한다. 모든 과거 Student의 모든 온라인 전이를 전수 조사한 결과로 해석하지 않는다.
- representation.py는 기존 E10의 original 경로에서 20개 회차 시작 텐서를 반환한다. 정답은 정책 실행을 완료한 뒤 계산한다. E10 개발용 주행의 보상·비용·길이와 완전 일치를 확인한다.
- discovery.py는 E18의 개발 과제를 재생하고 동결 G·F와 분산 대조 세 경로를 계산한다. 각 분기의 실제 행동과 공개 이력을 5회까지 비교하고 6회 첫 두 후보의 일치를 검사한다. 미발견과 표본 분산은 미래 관측 및 정답 없이 계산한다.
- start.sh는 지정된 작업을 시작한다. device.sh가 V100의 프로세스와 사용량, 프로젝트의 두 장치 잠금 및 작업 잠금을 검사한다. pending.py는 재생 검사가 끝난 경우에만 빈 장치에 E20 43–46을 개별 배정한다. 완료 파일을 덮어쓰기 위한 실행은 하지 않는다. 작업 로그와 종료 코드는 결과 디렉터리의 logs에 저장한다.

## CPU에서 재검산

프로젝트 루트에서 아래 순서대로 수행한다. 원본 주행은 다시 실행하지 않는다. 각 분석은 그 실험의 로컬 CSV를 다시 만드는 명령이다. 환경의 Python은 f1을 사용한다.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B studies/latent_next/test_next.py
python -B studies/latent_next/probe.py
python -B studies/latent_next/verify_probe.py
python -B studies/latent_next/recheck_z.py
python -B studies/latent_next/gate_eval.py
python -B studies/latent_next/verify_gate.py
~~~

verify_probe.py는 가중 최소제곱을 증강 행렬로 다시 풀어 72개 목표 오차를 확인한다. [직접 z 오차](../../research/protocols/20261218_E19_readback.md)는 기록된 동일 행을 사후에 읽기만 한다. verify_gate.py는 과제별 후반 경로 인덱싱으로 모든 회차와 누적 지표를 확인하고, 동일 시드·과제 bootstrap을 명시적인 표본 인덱스로 재구성한다. test_next.py는 회차별 독립 예산, 회귀 가중치, 시점 순서, 처치 상호작용 및 판정 규칙을 합성 입력으로 검사한다.

## 보고 및 통신

report_next.py는 검산된 데이터를 읽어 결과 문서와 ready.json을 갱신한다. local_runs.py는 프로젝트의 publish 클라이언트로 로컬 W&B에만 기록한다. E19 W&B의 Return과 Cost는 여섯 probe가 공유하는 원본 주행이다. E20의 RandomRate는 동일 비율 조건부 배정의 기댓값이다. [W&B 사용 방법](../../research/WANDB.md)

finish.py는 평가/학습을 배정하지 않는다. 완료 후 통계 계산, 검산, Fable 검토, 문서 생성, 로컬 W&B 기록과 기존 채팅의 결과 알림을 연결한다. notify_once.py는 사용자가 지정한 현재 스레드와 기존 원장을 대조하고 검산 완료된 보고서만 처리한다. 재검산만 할 때에는 위 CPU 명령만 사용한다.
