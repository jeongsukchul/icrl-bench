# DarkPoint 실시간 W&B 기록

로컬 서버의 `icrl-bench` 프로젝트에서 `source=live` 태그를 선택한다. [기존 오프라인 기록](offline.md)은 별도 스냅숏이다. 자동 기록용 ID는 설정과 seed에서 생성되므로 같은 실험을 다시 시작할 때는 같은 로그에 이어 쓰고 독립 반복은 seed 또는 study 이름을 바꾼다.

## 최초 인증

서버의 대화형 셸에서 아래 명령을 실행한다. [로컬 계정의 API 키](http://127.0.0.1:8080/authorize)는 프롬프트에서만 입력한다.

```bash
python3 ~/sukchul/icrl-bench/tools/login_local_wandb.py
```

인증을 확인한 로컬 키만 `~/.config/icrl-bench/local-wandb.key`에 권한 0600으로 저장한다. 실시간 수집과 오프라인 가져오기가 이 키를 공유한다. 클라우드 로그인은 유지한다. 인증 상태는 `~/.local/share/icrl-wandb-server/import-runs --check-login`으로 확인하고 키 교체 시에만 `--login`을 사용한다.

## 평가 그래프의 시간축

`icrl-bench`의 개인 워크스페이스에서 ID와 OOD 섹션은 X축을 `axis/episode`로 설정했다. 기존 차트를 열어 뒀다면 새로고침한다. K=20에서 각 곡선은 1부터 20까지다. W&B Step은 기록 순서다. 오프라인 수집은 평가가 먼저이고 실시간 수집은 마지막에 평가가 추가되므로 Step으로 비교하면 두 곡선이 멀리 떨어진다. 새 워크스페이스를 만들거나 개별 패널에 축 설정이 있으면 X축에 `axis/episode`를 선택한다. 학습량별 지표는 `eval_ID`, `eval_OOD`로 구분한다.

## 실행 범위

현재 서버에서 `icrl-live.service`가 학습과 별도 프로세스로 동작한다. 기본 감시 폴더는 저장소의 runs와 로컬 W&B 작업 디렉터리의 mirror다. darkpoint, paired_darkpoint, teacher_dims, crax_darkpoint로 시작하는 실험군을 감시한다. 새 원격 경로는 `~/.local/share/icrl-wandb-server/live/mirror.sh`에 등록한다. 현재 등록된 원격 실험은 A6000 paired/strict, Blackwell teacher_dims_1214와 vanilla_1600이다. SSH 연결이 끊기면 해당 소켓을 다시 연결해야 한다. 키를 GPU 서버로 전달하지 않는다.

- 로컬 감시 주기는 15초, 원격 로그 수집 주기는 약 1분이다. 계정 인증 후 감시 대상 파일의 첫 행부터 읽는다.
- `icrl-offline-sync.timer`가 15분 간격으로 멀티모달 실험 등 로컬 DarkPoint 결과를 추가 확인한다. 같은 study, method, seed의 실시간 Run이 있으면 스냅숏 업로드를 건너뛴다. XLand는 수동 가져오기에만 포함한다. 사용자 서비스는 사용자 세션과 로컬 서버가 실행 중일 때 동작한다.
- train, archive, validation을 분리한다. eval_ID와 eval_OOD는 체크포인트별 지표, ID와 OOD는 최종 평가의 에피소드별 곡선이다. violation_prefix는 누적 초과 에피소드 비율이고 any_violation은 한 번이라도 초과한 과제 비율이다.
- 원격 서버에서 가져오는 파일은 설정·지표·평가 JSON과 완료 정보로 제한한다. W&B에는 수치와 허용한 설정만 기록한다. replay와 모델은 전송하지 않는다.
- 상태 파일의 waiting은 인증 대기, starting은 worker 시작, streaming은 worker 실행, finished는 기록 종료다. 실제 수신 여부는 해당 run 페이지에서 확인한다.

```bash
systemctl --user status icrl-live.service icrl-live-mirror.timer icrl-offline-sync.timer
cat ~/.local/share/icrl-wandb-server/live/status.json
journalctl --user -u icrl-live.service -u icrl-live-mirror.service -n 20
```
