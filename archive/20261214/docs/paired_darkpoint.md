# DarkPoint posterior 비교

[단일 설정](../configs/studies/darkpoint/paired.yaml)에서 비교군, 훈련 seed, 전이 예산, 정책 폭, UTD, 표본 수, 갱신 간격, 평가 조건을 지정한다. 이 설정은 DarkPoint 전용이다. K=20, horizon=75를 사용하는 Teacher 준비 자료를 검증한다.

| 비교군 | history 이외의 actor·critic 입력 |
|---|---|
| history | 32차원 영벡터 |
| point | 공개 evidence를 받는 RMA의 점 추정 |
| gaussian | 대각 Gaussian에서 생성한 16개 중 균일 표본 |
| fm_mean | 같은 FM이 만든 16개의 평균 |
| fm_sample | 같은 FM이 만든 16개 중 균일 표본 |
| fm_tilt | 같은 FM이 만든 16개 중 Teacher 비용으로 가중한 표본 |
| history_full | 영벡터를 쓰며 전체 예산을 Student에 쓰는 별도 기준선 |

모든 Student는 무작위 초기화한 SCARED를 사용한다. 같은 seed의 초기 정책과 Q에서 latent 입력 열은 0이다. History encoder 폭은 64이며 actor와 critic의 입력 폭은 96이다. 준비된 Teacher와 추정기를 동결한다. 공개 관측과 이력으로만 후보를 생성한다. Tilt는 각 후보 z와 공개 상태를 Teacher의 cost value에 넣는다. 실제 환경의 숨은 배치를 사용하지 않는다.

- 동일 학습량 비교에서 Teacher 1,999,975 및 archive 999,425 전이를 공통 준비 비용에 넣고 Student가 27,000,600개를 새로 수집한다. history는 준비 모델을 사용하지 않으므로 history_full에서 30,000,000개를 모두 Student에 배정한다.
- 고정 Teacher와 archive를 공유하는 조건부 비교다. 세 seed는 정책 학습의 변동성을 측정한다. 추정기 사전학습 seed는 42로 고정한다. 세 추정기의 감독학습은 같은 분할에서 유효 전이 8,014,774개를 재사용한다.
- Gaussian과 FM은 고정된 대칭 잡음에서 후보를 생성한다. FM 적분은 Euler 16회다. 8스텝마다 후보를 갱신하고 그 사이에는 선택한 z를 유지한다. 매 내부 에피소드 첫 스텝에도 갱신한다.
- 후보는 Teacher 좌표로 복원하고 [-1,1] 범위로 제한한다. 선택 뒤 같은 archive 통계로 표준화한다. 표본 추출과 tilt는 같은 범주형 난수를 쓴다. Tilt 온도는 기존 4,096개 학습 prefix에서 추정한 Teacher cost 점수 표준편차 0.4053028524를 고정했다. 높은 비용 가설에 더 큰 확률을 부여한다.
- 목표 UTD는 유효 Student 전이당 replay 학습에 제시하는 전이 수 64다. minibatch 경계에서 실제 비율이 달라질 수 있다. 평가 주기는 준비 비용 포함 100만 전이다. 첫 평가 전 Student 수집량은 공통 준비군에서 600개다.
- ID와 OOD를 각각 32개 과제로 평가한다. 평가 seed는 2026121001이고 내부 reset에서 history를 유지한다. 과제별 raw 결과는 각 실행의 evaluation JSON에 보존한다. report는 모든 실험의 최종 평가가 완료되고 평가 과제 해시와 지표가 일치할 때만 seed·방법·분포·에피소드별 CSV를 쓴다.

## 명령

저장소 루트에서 CRAX_ROOT를 crax 패키지의 상위 폴더로 지정한다. SOURCE는 teacher, archive, models/fm이 들어 있는 기존 preparation의 절대 경로다. OUTPUT은 새 결과 전용 경로다. prepare 단계는 누락된 Gaussian과 점 추정기를 같은 훈련 예산으로 학습한다.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
python tools/run_paired_darkpoint.py plan --source "$SOURCE" --output "$OUTPUT"
python tools/run_paired_darkpoint.py prepare --source "$SOURCE" --output "$OUTPUT"
python tools/run_paired_darkpoint.py train --source "$SOURCE" --output "$OUTPUT" --arm fm_tilt --seed 42
python tools/run_paired_darkpoint.py report --output "$OUTPUT"
```

train에서 arm과 seed를 생략하면 전체 조합을 순차 실행한다. 같은 출력 폴더에서 설정을 바꿀 수 없다. 3개 GPU용 `tools/paired_queue.py`는 seed별 방법의 순서를 회전해 GPU별 대기열을 생성한다. `tools/paired_a6000.sh`는 작업 시작 전 점유 여부와 여유 공간을 확인한다. 실행 도중 별도 작업이 GPU를 사용하기 시작하면 다음 작업 시작 시 큐를 중단한다. 종료 코드 32는 GPU 점유, 33은 모델 누락, 34는 디스크 여유 부족이다.
