# 로컬 실험 기록과 W&B 비교

[DarkPoint 실시간 run 설정](live_wandb.md)

## 공식 W&B 화면에서 시드별 결과 비교

[DarkPoint 파이프라인 검토 가이드](darkpoint_pipeline_review.md)에서 일반형과 멀티모달의 필터 및 검증 명령을 확인할 수 있다.

서버의 SSH 터미널에서 첫 명령으로 파일 수를 확인하고 두 번째 명령으로 전체 스냅숏을 수동 반영한다. 인증은 [실시간 W&B와 공유하는 로컬 키](live_wandb.md)를 재사용한다. 진행 중인 DarkPoint는 자동 동기화되므로 매번 실행할 필요가 없다.

```bash
~/.local/share/icrl-wandb-server/import-runs --check
~/.local/share/icrl-wandb-server/import-runs --refresh
```

외부 PC에서는 아래 명령으로 터널을 유지하고 [로컬 W&B](http://127.0.0.1:8080)에서 `icrl-bench` 프로젝트를 연다.

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 7777 user@SERVER_ADDRESS
```

1. Runs에서 `snapshot=current`와 `task=DarkPoint` 또는 `task=DarkPoint-Multimodal`을 선택한다. 일반형은 `study=darkpoint_strict`, `seed_role=training`으로, 멀티모달은 `job=evaluation`, `modes=2` 등으로 좁힐 수 있다.
2. **Group by → Group**을 선택한다. 예를 들어 `DarkPoint · strict · fm_sample · seed 42`와 같은 설정의 다른 학습 시드가 묶인다. 그룹 이름 끝의 식별자는 평가 시드, 후보 수 등 세부 설정을 구분한다. `method=fm_sample` 등으로 방법을 좁힐 수 있다.
3. 학습량을 맞춰 비교할 때는 `eval_ID`, `eval_OOD`를 총 전이 수 기준으로 따로 본다. `ID`, `OOD` 곡선은 각 실행의 마지막 평가라 체크포인트가 다를 수 있다.

`seed_role=estimator`는 추정기 시드, `fixed`는 고정 대조군, `aggregate`는 이미 집계된 결과다. 전체 이름과 그룹은 [run_groups.csv](../outputs/offline/run_groups.csv)에 있다. 가져오기 명령은 현재 index.json의 W&B 파일만 사용한다. 로컬 서버에 동일한 ID가 있으면 이름, 그룹, 작업 유형과 태그만 갱신하고, 이전 스냅숏은 일괄 전송하지 않는다.

## HTML로 보기

1. VS Code Remote SSH에서 `outputs/offline/index.html`을 다운로드해 로컬 브라우저로 연다. JavaScript를 실행할 수 있는 일반 브라우저가 필요하다. 그래프와 수치가 파일에 내장되어 있다.
2. 실험군 → 데이터 → 시드를 고르고 왼쪽에서 최대 6개를 선택한다. 곡선 위에 마우스를 올리면 각 기록의 가장 가까운 x와 수치가 나온다. 학습량이 다르면 범례와 경고를 확인한다.
3. 아래 수치 표에서 한 조건을 고르고 파라미터, 원자료 경로, W&B 파일 위치를 확인한다. 선택 데이터 CSV는 현재 선택한 곡선들의 반올림 전 수치를 내보낸다. CSV의 비율은 0~1 범위다.

서버에서 갱신되는 화면을 보려면 프로젝트 루트에서 아래 명령으로 보고서 폴더만 열고 VS Code의 포트 탭에서 8765를 로컬로 전달한다. 로컬 브라우저로 http://127.0.0.1:8765/ 에 접속한다. 작업이 끝나면 Ctrl+C로 닫는다.

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory outputs/offline
```

## 갱신

프로젝트 환경에서 실행한다. HTML과 CSV에는 NumPy만 있으면 된다. W&B 기록까지 만들려면 W&B SDK가 필요하다. 새 환경에서는 프로젝트의 logging 추가 의존성을 설치한다. 설치 후에는 모듈 실행 대신 `icrl-offline` 명령을 쓸 수도 있다.

```bash
# 현재 데이터를 HTML, CSV, W&B 오프라인 파일로 저장
PYTHONPATH=src python -m icrl_bench.tracking.offline

# W&B 기록 없이 화면과 CSV만 갱신
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only

# 60초마다 파일 갱신. 브라우저에서 새로고침
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only --watch 60

# 특정 실험군을 별도 폴더로 추출
PYTHONPATH=src python -m icrl_bench.tracking.offline --study darkpoint_strict --output outputs/strict
```

학습 중인 Python 프로세스에 연결하지 않고 로컬에 저장된 로그를 읽는다. 원격에서 복사되지 않은 정보는 나타나지 않는다. W&B는 offline 모드로만 실행하며 클라우드 업로드는 하지 않는다. 같은 프로젝트에서 내용이 바뀐 기록만 새 스냅숏으로 남긴다. 과거 스냅숏을 포함한 전체 목록은 snapshots.json이다. 현재 비교 대상은 index.json을 기준으로 확인한다. HTML 전용 갱신 후 변경된 조건은 새 W&B 기록을 만들 때까지 wandb 경로가 비어 있을 수 있다.

## 데이터 해석

|그룹|가로축과 의미|
|---|---|
|train|각 학습 로그가 기록한 환경 전이, optimizer 업데이트 또는 epoch|
|eval_ID, eval_OOD|준비 비용 포함 총 전이별 K개 에피소드의 누적 Return, 평균 Cost, 에피소드 위반율|
|ID, OOD|각 조건의 가장 최근 평가에서 k=1,…,K의 적응 곡선|
|ID_reset, OOD_reset|XLand의 에피소드별 이력 초기화 대조군|

- metrics.csv는 모든 곡선의 수치다. 과제별 원본은 DarkPoint의 evaluation JSON 안 by_trial, 통제 실험의 curves.csv 옆 trials.csv, XLand의 ID/OOD NPZ에 남는다. XLand Teacher는 각 실험군의 eval-920 폴더에서 평가를 읽는다.
- 누적 에피소드 위반율은 k까지의 모든 완료 에피소드 중 위반 비율이다. 한 번 이상 위반한 과제 비율은 별도 지표다. XLand의 비용·예산은 해당 없음으로 처리한다.
- M1, M2, M4는 가능한 목표의 개수다. 같은 추정기를 여러 조건에서 평가할 수 있다. 시드는 학습 또는 추정기 시드이며 fixed는 고정 대조군, aggregate는 CSV에 개별 시드 구분이 없는 결과다. darkpoint_decision은 감사에서 통과한 matched의 전체 geometry 곡선만 사용한다.
- 현재 변환기는 [records.py](../src/icrl_bench/tracking/records.py)의 DarkPoint, Experiment C, XLand 형식을 지원한다. 이전 F1 로그와 임의의 외부 W&B 파일은 자동으로 가져오지 않는다. [기존 공통 인터페이스 설명](../archive/20261214/docs/icrl_interfaces.md)
