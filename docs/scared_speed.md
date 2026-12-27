# DarkPoint SCARED 실행 옵션

`tools/run_crax_fm_scared_tilt.py`와 `tools/run_paired_darkpoint.py`가 같은 학습기를 사용한다. 두 프로그램 모두 옵션 생략 시 기존 경로를 사용한다. 아래 예시는 [README의 실행 환경](../README.md)에서 GPU 한 장을 선택한 후 새 출력 폴더에 적용한다.

| 설정 | 연산 | 비교 조건 |
|---|---|---|
| `--execution reference` | CPU replay, 기존 minibatch 코드 | 기본 설정 |
| `--execution scan` | GPU replay, 한 번에 최대 64회 순차 업데이트 | 기존 microbatch 단위 유지 |
| `--execution shared` | GPU replay, FP32 full batch, TD와 online 사이에 인코딩 공유 | microbatch 32로 고정 |
| `--execution blackwell` | 공유 인코딩, cuDNN BF16 attention 및 TF32 | Blackwell 전용. 별도 정밀도 비교 필요 |
| `--preserve-microbatch-rng` | 기존 microbatch 단위로 dropout, 행동 잡음, TD head 난수 생성 | shared 전용. 배치 크기가 microbatch 크기의 배수여야 함 |
| `--pack` | 짧은 이력과 유효 critic 입력만 계산 | shared 또는 blackwell, 배치 32 |
| `--async-replay` | 수집 결과를 GPU에 직접 넣고 저장을 학습과 겹침 | GPU replay 필요. 저장 완료 후에만 체크포인트 기록 |
| `--no-event-summary` | 정책의 입력에서 보상·비용 사건 요약 8개 제거 | 새 초기화 필요. 동결 추정기의 입력은 유지 |

## 실행 예

일반 SCARED를 논문 네트워크 폭으로 학습한다. 추가 사건 요약을 제외한 비교를 하려면 양쪽에 `--no-event-summary`를 추가한다. 기존 Phase 3D 정책은 사건 요약을 사용했다.

```bash
python tools/run_crax_fm_scared_tilt.py --arm scared --output runs/darkpoint_speed_v1/seed_42 \
  --seed 42 --total-steps 30000000 --worlds 64 --round-steps 65536 --utd 64 \
  --replay-trials 4096 --eval-every 1000000 --eval-worlds 32 --eval-seed 2026121001 \
  --execution shared --pack --async-replay

python tools/run_paired_darkpoint.py train --source "$SOURCE" \
  --output runs/darkpoint_speed_v1/paired --arm fm_mean --seed 42 \
  --execution shared --pack --async-replay
```

비교군은 같은 실행 옵션을 쓴다. 메모리 사용량은 긴 이력이 많은 배치를 처리할 때 필요한 최대치로 잡는다. 실행 프로필과 평가 조건은 각 실행의 config.json에 보존한다. 장기 학습에 적용하기 전에 같은 기기에서 작은 실행과 기존 경로의 정밀도를 비교한다.

## 길이와 난수

* 동일한 NumPy RNG로 32개를 먼저 추출한다. 각 행의 valid는 처음부터 연속이어야 한다. 24개 이상이 768 전이 이하이고 합계가 20,480 이하이면 짧은 24개는 769 frame, 긴 8개는 1,501 frame으로 처리한다. 그 외에는 전체를 계산한다. 담기지 않는 행을 재추출하지 않는다.
* 입력 통계, 임베딩 dropout과 위치 인코딩은 원본 순서를 사용한다. 길이별 처리는 그 이후에 수행한다. 에피소드 경계에서 attention을 끊지 않는다. 마지막 전이의 다음 관측을 보존하고 Transformer 출력의 행 순서를 복구한다.
* 행동 잡음과 TD head 추출은 원래 크기에서 생성한다. critic이 받는 시점은 replay와 actor에 대해 t, TD에 대해 t+1이다. 각 입력을 정렬한 뒤 같은 valid 위치를 사용한다. 7개 discount와 critic별 reward와 cost를 유지한다. 32개 전체에서 PopArt, dual, gradient clipping, Adam 및 target을 한 번씩 갱신한다.
* `--execution shared`의 기본 난수 분할 단위는 전체 배치다. 기존 8행 분할과 맞추려면 microbatch 설정 8을 유지하고 `--preserve-microbatch-rng`를 추가한다. 실제 연산과 난수 분할 단위는 각각 `effective_microbatch`와 `rng_microbatch`에 기록한다. 부동소수점 합산 순서가 바뀌므로 학습 결과가 비트 수준에서 같다는 보장은 없다.
* Phase 3E처럼 이미 구성된 public 입력을 사용하는 정책에는 학습할 이력 Transformer가 없다. 이때 `--pack`은 유효 전이 합계가 35,840 이하인 배치에서 critic의 입력만 압축한다. 초과 시 전체 배치를 처리한다.
* `--fm-refresh single`은 FM Sample의 같은 범주형 인덱스를 먼저 뽑아 선택한 잡음만 적분한다. `--fm-refresh compact`는 FM Mean의 갱신 대상만 8·16·32·64개 단위로 모은다. 두 옵션은 훈련 전용이다. FM Sample에 소규모 환경 묶기를 적용하지 않는다. 평가와 tilt, 후보 통계를 쓰는 실험은 전체 후보를 유지한다.

## 학습량과 지표

[논문 표 2](https://arxiv.org/pdf/2509.25582#page=16)의 Transformer 64차원, 4층, 8 heads, 배치 32와 K=20, H=75를 사용한다. [공개 설정](https://github.com/moeiniamir/SCARED/blob/4d6ac5bdff7e97d55274e8727e4b13b29acebcfa/crl2_mujoco_config.yaml)에 명시된 1,000회 업데이트와 유효 UTD 64는 서로 다른 학습 예산이다. UTD는 누적 사용한 유효 replay 전이를 실제 Student 수집량으로 나눈 값이다. 한 배치 경계의 초과분을 다음 라운드에 반영한다.

고정 업데이트 횟수의 별도 대조군을 만들 때에는 일반 SCARED 명령에서 `--utd 64`를 빼고 `--updates-per-round 1000 --worlds 20 --round-steps 30000 --eval-every 90000`을 사용한다. 평가 및 최종 학습 경계는 라운드를 잘라 해당 라운드에도 1,000회를 적용하므로 전체 예산과 평가 주기를 30,000의 배수로 둔다. 이 대조군은 공개 학습 일정의 근사다. CRAX의 전이 집계와 replay 4,096개는 공개 설정과 차이가 있다.

`metrics.jsonl`의 `collection_seconds`에는 장치 replay 삽입 요청과 동기화가 포함된다. `learner_seconds`에는 첫 컴파일과 대기 중인 GPU 작업도 포함될 수 있다. `replay_wait_seconds`는 업데이트 후 저장 대기 시간이다. `packed_updates / learner_updates`를 함께 확인한다. 긴 이력으로 채워진 학습 초기에는 이 비율이 작다.

## 선택 기준

2026-12-15 V100에서 같은 FP32 공유 인코딩을 사용하고 가속 옵션을 켜고 끈 결과다. seed 42, 후반 replay, 컴파일 이후 기준이다.

| 구간 | 전체 계산 | 가속 | 사용한 배치 |
|---|---:|---:|---|
| 일반 SCARED 학습기 | 33.55초 | 17.01초 | 131회 중 125회 길이 제한 통과 |
| FM Mean + SCARED 수집부터 replay 저장 및 학습까지 | 16.41초 | 9.63초 | 8,192 전이, 50회 모두 길이 제한 통과 |

1. 신규 A/B 비교에서는 양쪽 모두 `--execution shared --pack --async-replay`를 사용한다. 기존 실행과 같은 microbatch 연산 및 난수 분할이 필요하면 `--execution scan`으로 시작한다. 길이 제한을 넘는 배치에서 전체 계산이 필요하므로 최대 메모리도 확인한다.
2. FM은 기본값 `--fm-refresh dense`를 유지한다. 선추출과 부분 갱신의 시간 절감은 이 조건에서 각각 0.6%, 0.8%였다.
3. 같은 가속 경로를 131회씩 3번 반복했을 때 최종 파라미터가 일치했다. 전체 계산과 가속 사이에서는 연산 순서 차이가 누적될 수 있다. 두 방식의 정책 성능과 장기 학습 시간은 별도 비교가 필요하다.

## NHN B200 동시 실행

동시에 준비된 독립 작업이 두 개 이상이면 [B200 실행기](../tools/run_gpu_batch.py)가 한 장에 최대 네 개씩 묶어 전용 CUDA MPS 서버에서 실행한다. 학습과 짧은 평가처럼 길이가 크게 다른 작업은 별도 묶음에 넣는다. 혼자 남은 작업은 MPS 없이 실행한다. 각 묶음이 모두 끝난 뒤 다음 묶음을 시작한다.

작업의 Python 인자와 완료를 확인할 JSON 파일을 지정한다. 시드별 출력 폴더를 분리한다. 각 JSON 파일의 최상위 `completed` 값이 `true`인 작업은 건너뛴다. 아래는 Phase 3F의 두 평가를 실행하는 예다.

```json
[
  {"name":"probe_donor_s44","args":["run.py","shuffled2","44","--probe"],"result":"evaluation/probe_donor_s44/result.json"},
  {"name":"probe_zero_s44","args":["run.py","fm_sample","44","--probe"],"result":"evaluation/probe_zero_s44/result.json"}
]
```

작업 디렉터리에서 실험 환경을 불러오고 `CUDA_VISIBLE_DEVICES`에 배정된 GPU 1의 전체 UUID를 지정한다. `--plan`은 배정 계획만 출력한다.

```bash
python ../../tools/run_gpu_batch.py jobs.json --status logs/group.json --plan
python ../../tools/run_gpu_batch.py jobs.json --status logs/group.json
```

공유 GPU 잠금 획득 후 소유권과 유휴 상태를 확인한다. GPU가 이미 사용 중이면 새 작업을 올리지 않는다. 실행기는 XLA 메모리 선할당을 해제하고 전용 서버의 클라이언트 PID를 확인한다. 각 작업 로그는 상태 파일과 같은 디렉터리의 `<name>.log`에 남긴다. `unverified`는 완료 파일이 있으나 MPS 연결을 확인하지 못한 경우다. `--require`는 선행 완료 파일을 확인하고 `--before`는 기존 대기열이 지정 파일을 이미 만들었으면 실행을 양보한다.

2026-12-16 DarkPoint 단기 실측에서 FM + SCARED의 기본 단독 대비 합산 처리량은 MPS 두 개 1.53배, 네 개 2.62배였다. 한 작업당 유효 전이 12,288개와 업데이트 26회 기준이다. 네 개는 측정한 최대 개수다. 긴 학습의 실제 완료 시간은 시드별 데이터 수집과 평가 시간에 따라 달라진다.

## RTX PRO 4500 Blackwell

사용 가능한 장치에 한 작업씩 먼저 배정한다. DarkPoint MJX 수집 또는 Teacher PPO 작업이 더 있으면 같은 실행기에 `--blackwell-root`로 기존 `gpu-<번호>.lock` 파일과 최신 `resource_controls/gpu_holds.json`이 있는 프로젝트 경로를 지정한다. 0–3번 중 배정된 UUID 한 개만 사용하며 동시 실행은 최대 두 개다. MPS 두 개의 합산 처리량은 단독 대비 MJX 수집 1.69배, Teacher PPO 1.74배였다. 두 값 모두 해당 구간만 측정했다. FM 지도학습은 1.04배여서 기본적으로 한 작업씩 실행한다.
