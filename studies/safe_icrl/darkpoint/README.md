# DarkPoint 연구 검산과 결과 공개

[연구 판단](../../../research/SYNTHESIS.md) · [보고서 모음](../../../runs/track_a_1215/transfer_interventions_1217/synthesis/REPORTS.md) · [W&B](../../../research/WANDB.md)

## 재현 범위

- original은 E01–E04와 E06의 실행 코드 사본이다. E04는 원격에서 사용한 train.py, prepare.py, study.yaml과 평가 코드가 포함된다. e05는 추정기 학습 및 평가 사본, e07은 이력 재생 및 교차 측정 코드다. runtime은 실험 시점의 관련 모델·환경 모듈과 라이선스다. 해시를 대조할 때 이 사본을 사용한다.
- 원래 실행기는 파일 위치를 기준으로 입력을 찾는다. 재실행 시 실험별로 별도의 작업 디렉터리를 만들고 해당 사본, 입력, 검증된 설정을 그 디렉터리에 배치한다. e07은 e05와 같은 작업 디렉터리와 모델 사본을 사용한다. runtime을 Python 경로에 둔다. 현행 실행 디렉터리에 덮어쓰지 않는다.
- 데이터를 Git에 넣지 않았다. 기존 Teacher·아카이브·모델·시뮬레이터 의존성은 별도다. 평가 파일의 경로와 해시는 [입력 목록](../../../research/evidence/2026-12-17/inputs.csv)에 있고, 경로 기준은 아래 STUDY다. Teacher는 runs/darkpoint_order_1216, E04의 기준 평가 코드는 runs/darkpoint_phase3cd_1215/general에 있다. E02 원자료에 실행 코드 해시가 없는 경우 not_embedded로 표시했다. 전체 원격 시스템을 재구축하는 패키지는 아니다.

## CPU 검산

프로젝트 최상위에서 시작한다. 이 머신의 env.sh는 로컬 Python, 임시 폴더와 CPU 설정을 준비한다. 검산과 보고서는 NumPy와 표준 라이브러리만으로 실행된다. 별도 데이터 위치는 DARKPOINT_STUDY로 지정하고 이 경우에도 주변 Teacher 디렉터리의 상대 경로를 유지한다.

```bash
STUDY=runs/track_a_1215/transfer_interventions_1217
sha256sum --check research/evidence/2026-12-17/SHA256SUMS
cd "$STUDY"
source env.sh
cd ../../../studies/safe_icrl/darkpoint
"$PY" -m unittest discover -s tests
"$PY" review.py
MPLCONFIGDIR="$TMPDIR/mpl" "$PY" plots.py
```

입력 검산은 evidence.py, 등록 기준은 decisions.py, 교차 비교는 cross_report.py, 사후 분해는 decompose.py에 있다. reports/seeds.csv와 원래 out, first, matched, bw/training 저장물이 필요하다. synthesis의 CSV와 Markdown은 검산 결과다. 최초 등록 조건은 research/protocols에 있다. 사후에 원칙을 바꿔 과거 판정을 덮어쓰지 않는다.

## 진행 중인 프로젝트

- 프로젝트 최상위에서 `bash studies/safe_icrl/darkpoint/start_services.sh`를 실행하면 tmux의 dti1217review, dti1217trainlog와 기존에 연결해 둔 dti1217chat이 시작된다. 기존 같은 이름의 세션을 중복 생성하지 않는다. 학습·평가를 시작하지 않는다.
- review.py --watch --publish-local은 15초 간격으로 로컬 수신 파일의 변경을 감지한다. KST 날짜가 바뀌어도 일지를 작성한다. 자동 리포트에는 검산한 조건만 공개한다. ID 또는 OOD가 비면 접수 상태를 유지한다. E04는 6개 Student 모두의 최종 2분할을 확인해야 판정한다. 보고서 생성과 W&B 기록을 분리했다. W&B 장애 시 5분 뒤 재시도한다.
- synthesis/REPORTS.md, synthesis/reports/E##.md가 고정 주소다. synthesis/ready.json은 가설 단위 완료 표시다. 일지는 synthesis/today.md, daily/와 events.md에 저장한다. 검산 오류는 synthesis/error.txt, 로컬 서버 오류는 synthesis/publish_error.txt와 logs/publish.log를 확인한다. 오류가 있으면 직전 보고서의 마지막 확인 시각에 유의한다.
- W&B 재기록은 같은 환경에서 `"$PY" publish.py`로 수행한다. 고정 길이 Run의 검증 영수증은 synthesis/wandb에 보관한다. student_log.py는 원본 metrics.jsonl에서 E04 훈련만 별도 전송한다. 설정된 로컬 키 파일은 복사하거나 저장소에 넣지 않는다.
- 보고서 감시 중지는 해당 실험의 synthesis/STOP, 훈련 로그 전송 중지는 synthesis/wandb/STOP 파일을 만든다. 학습 큐의 STOP과는 경로가 다르다. 재부팅 시 tmux는 재시작해야 한다.
- 판정이 바뀌면 검토 대기열에서 독립 검토 후 연구 기록을 갱신한다. 자동으로 새로운 훈련을 할당하지 않는다. 검토를 마치면 `"$PY" snapshot.py --index --freeze YYYY-MM-DD`로 새로운 날짜의 경량 근거를 저장한다. 같은 날 후속본은 날짜 뒤에 -b를 추가한다.

## 채팅 알림

- 검증된 보고서의 ready.json과 Markdown 완료 시각 및 전체 방법·시드 수가 일치할 때만 Codex의 연결된 채팅에 알린다. 한 실험이 한 번의 요약 요청을 만든다. Codex 대기열을 사용하므로 해당 채팅의 응답이 진행 중이거나 사용량 제한이 걸리면 지연될 수 있다.
- 활성화 이전 완료 항목은 baseline으로 보존한다. 처음 연결할 때만 해당 채팅에서 명시적 사용자 요청에 따라 notify_chat.py --bind-current를 사용한다. 연결 정보와 접수 ID는 Git에서 제외된 synthesis/chat/delivery.json에 저장한다. 기존 알림 대상을 다른 대화로 자동 변경하지 않는다.
- 대기열 접수와 사용자의 열람은 별개다. 로컬 Codex 데몬이 오프라인이면 60초 후 재확인한다. 제출 도중 타임아웃 또는 재개 경고가 있으면 중복을 피하려고 해당 항목의 재전송을 보류한다. synthesis/chat/error.json, delivery.json 및 채팅의 대기열을 확인한다.
- 알림만 멈출 때는 실험 디렉터리의 synthesis/chat/STOP 파일을 만든다. 재개할 때 그 표시를 지우고 start_services.sh를 다시 실행한다. 재부팅 후에도 같은 방식으로 기존 연결을 복원한다. 로그는 logs/chat.log에 있다.
