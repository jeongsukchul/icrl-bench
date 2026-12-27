# Symbolic Alchemy · E11 및 E12

[사전 계획](../../research/protocols/20261217_alchemy.md) · [Teacher 비교](../../runs/track_a_1215/alchemy_e11_1217/reports/E11.md) · [추론 및 정책 전환](../../runs/track_a_1215/alchemy_e11_1217/reports/E12.md) · [그래프](../../runs/track_a_1215/alchemy_e11_1217/reports/adaptation.png)

P9의 task, estimate, student, rl 모듈과 control.npz를 읽는다. 원래 P9와 분리된 폴더에 새 체크포인트를 쓴다. 기존 시드 폴더에 학습을 덮어쓰지 않는다. 학습 전용 CLI는 train.py SEED, 평가 전용은 assess.py SEED다. 현재 저장물 기준 V100 4·5·6에 각각 시드 42·43·44를 배정했고 각 시드 안에서 여섯 방법을 병렬 학습했다. GPU 동작에는 실험 폴더의 gpu.sh를 통해 장치와 잠금을 검사한다. 공식 Alchemy 재생은 CPU에서 진행한다.

저장한 과제별 원자료 out/{seed}/eval.npz에서 reward, action, outcome, before, after, resolved의 축은 개입 9 × 방법 6 × ID·순서 OOD × 초기 후보 8·48 × 순서와 잡음 반복 32 × 실제 규칙 48 × 회차 10이다. 점추정기에는 전환 세 종류가 항등 대조다. 9개 조건 중 그 세 조건은 표에서 중복 제거한다. 나머지는 결과가 같아도 그대로 보존한다. 비용과 예산이 정의되지 않아 저장하지 않는다. info 쪽의 마스크와 확정률은 남은 규칙을 사용하며 실제 규칙 인덱스는 환경과 oracle 대조에서만 사용한다. exchange 대조는 다른 규칙 번호로 배치한 독립 주행의 공개 증거를 가져온다.

저장된 자료를 검산하고 보고서를 재생성할 때는 icrl-bench 최상위에서 아래 명령을 실행한다. 이 명령은 추가 학습이나 네트워크 접속을 하지 않는다.

```bash
source runs/track_a_1215/alchemy_e11_1217/env.sh
"$PY" "$REPO/studies/alchemy/check.py"
( source official.sh && "$PY" "$REPO/studies/alchemy/replay_native.py" )
"$PY" "$REPO/studies/alchemy/report.py"
"$PY" "$REPO/studies/alchemy/plot.py"
```

W&B는 로컬에서만 쓴다. wb.py SEED train eval diagnostic은 완료 시 원본을 읽어 검증된 run을 건너뛴다. 각 판정의 비교군과 회차별 그래프 조회 방법은 해당 결과 보고서에서 확인한다. 기존 Fable 검토 중 결과 검토 첫 시도는 출력이 없어 축약한 지표로 재검토했다.
