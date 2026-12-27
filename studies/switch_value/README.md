# 한 번의 정책 전환 · E13–E16

[실험별 보고서](../../runs/track_a_1215/switch_value_1217/REPORTS.md) · [실행 전 계획](../../research/protocols/20261217_switch_value.md) · [Alchemy 후속 계획](../../research/protocols/20261218_information.md)

E13.py, E14.py, E15.py는 첫 5회 이력에서 출발해 유지와 한 번 전환을 각각 평가한다. E16.py는 새 난수의 Alchemy 두 후보를 생성한다. 모델 가중치는 동결한다. 실행기에 따라 필요한 보존 버전의 소스와 시뮬레이터가 달라 device.sh가 프로젝트의 기존 환경을 선택한다. 이 스크립트는 V100이 비어 있고 두 잠금이 모두 확보되는 경우에만 진행한다. 최초 실패한 DarkPoint 평가는 attempt1에 보존하고 최종 비교에서 제외했다.

## 이미 저장한 자료로 검산하기

저장된 분기별 원자료에서 아래 명령으로 선택 확률과 표를 재계산할 수 있다. icrl-bench 루트에서 f1 환경의 Python을 사용한다. 다음 명령은 학습·주행·외부 업로드를 하지 않는다.

```bash
python -m unittest discover -s studies/switch_value
python studies/switch_value/score.py E13 E14 E15
python studies/switch_value/audit.py E13 E14 E15
python studies/switch_value/chemistry.py
python studies/switch_value/info_score.py
python studies/switch_value/secondary.py
python studies/switch_value/report.py E13 E14 E15 E16
```

- raw 배열의 첫 차원은 유지, 전환 순이다. 각 출력 디렉터리의 시드·분할 npz에서 prob는 방법 × 과제의 전환 확률이다. 이산적 성공과 위반을 먼저 구하고 기대값을 취한다. 동점은 균등 배분하고 무작위 25%는 각 과제에 0.25를 준다.
- ID와 OOD는 분리한다. XLand 규칙 ID와 DarkPoint 시나리오는 개발용과 겹치지 않는다. Alchemy는 같은 규칙에 대해 별도 개발 난수와 평가 난수를 사용하고, 순서 OOD에서는 평가 난수와 같은 축 빈도를 유지한다.
- E13은 양 정책이 실제 경로에 맞춰 캐시를 업데이트한다. E14는 대표 개발 시드에서 aa_xland.py로 두 번째 정책의 자리에 동일한 FM 정책을 넣고 원 평가 배열을 대조한다. E15의 추가 동일성 검사는 E16을 생성할 때 원 개발 분기의 두 번째 슬롯까지 동일 가중치로 채워 수행했다.
- report.py는 검산된 원자료의 해시와 행 수를 확인해 완료 목록을 갱신한다. record.py는 로컬 W&B에 기록하고 읽어서 검증한다. notify.py는 기존에 연결한 채팅과 일치하는 경우에만 전송 장부를 통해 새 완료를 통지한다.
