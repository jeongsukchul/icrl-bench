# 정책으로 전달되는 과거 기록과 명시적 latent

## 주장의 범위

현재 관측과 공개 목표 또는 예산을 묶어 \(o_t^+\)로 쓴다. \(h_t\)는 정책이 직접 읽을 수 있는 과거 기록의 임베딩이다. \(z_t\)는 추정기가 만든 과제 코드다.

- **주 실험**은 \(\pi(a_t\mid o_t^+,z_t)\)로 과거 정보가 오직 명시적 코드를 통해 정책에 전달되는 구성을 검증한다. 이 표기는 시각·물리 관측까지 제거한다는 뜻이 아니다.
- **진단 실험**은 \(\pi(a_t\mid o_t^+,h_t,z_t)\)로 기록을 이미 읽는 정책에 과제 코드를 더하는 효과를 검증한다. 이 구성이 더 좋아도 코드 하나로 충분하다는 근거가 되지 않는다.
- **참조 모델**은 \(\pi(a_t\mid o_t^+,h_t)\)다. 명시적 과제 코드에 대한 감독은 없다.

과제 코드의 학습에 Transformer를 쓰는 것과 정책에 별도의 Transformer 기록을 전달하는 것은 독립된 선택이다. XLand의 학습 코드는 보조 정답으로 감독하는 동시에 PPO가 직접 갱신한다. 따라서 z만 읽는 결과라도 z가 오직 과제 정보만 담는다는 보장은 없다.

## 기존 결과 추적

저장된 실험 경로는 원래 프로젝트의 `runs/` 기준이다. 같은 이름의 알고리즘도 실행별 설정과 actor 호출부를 확인해야 한다.

| 실험 | actor가 직접 받은 입력 | 확인 근거 |
|---|---|---|
| F1TENTH RMA의 일반 motor | 현재 프레임과 z | `src/icrl_bench/rma/models.py`의 `act_with_latent`. 현재 프레임에 직전 입력 일부가 포함된다. 별도 Q 선택기 전체를 분류한 것은 아니다. |
| HalfCheetah FM+IP 10M | 공개 관측과 z | `CRAX_FM_SCARED_IP_10M_20261205/code/continue_crax_fm_scared_ip.py`에서 `head_input_size=public_size+code_size`, actor에 history 인자를 추가하지 않음 |
| HalfCheetah FM Transformer 20M, conservative control 및 IP | 공개 관측, h, z | `CRAX_SCARED_FM_TRANSFORMER_20M_20261206/conservative/{control,interaction_predictor}/protocol.json` 모두 `actor_history=true`. `code/eval_crax_conservative_fm.py`의 분기 확인 |
| 다중 과제 PPO-Lag의 기본 Direct-z adapter 경로 | 공개 관측과 z | `CRAX_MULTITASK_20M_20261208/code/tools/run_crax_multitask_posterior.py`의 기본 평가 호출과 `crax_multitask_posterior.py`의 `actor_history=False`, `native_latent_teacher.py`의 `action_from_code`. 개별 평가의 완료 여부나 성과를 뜻하지 않는다. |
| DarkPoint SCARED latent 비교 | history 단독 조건은 h와 0, FM mean·sample 조건은 h와 z | `CRAX_DARKPOINT_SCARED_LATENT_ABLATION_20261212/PROTOCOL.md` 및 `code/tools/run_crax_fm_scared_tilt.py`의 actor. history 64차원, z 32차원 |
| DarkPoint SCARED FM 30M joint 경로 | h와 z | `CRAX_DARKPOINT_SCARED_FM_CONTINUE_30M_20261213/code/tools/run_crax_fm_scared_tilt.py`. 정책과 FM을 각자 업데이트한다. |
| XLand frozen FM 및 기존 joint FM | 공개 시야·목표 정보와 z | `tools/eval_xland_posterior.py`, `src/icrl_bench/learners/ppo/xland_joint.py`. h는 추정기 안에서만 사용 |

## XLand 대조군

[기본 설정](xland_joint.md)을 유지한다. 과제별 에피소드 20회, 최대 243스텝, 구간 81스텝, 학습 시드 42·43·44, 평가 시드 2026121306, latent 시드 2026121308, ID·OOD 256개씩이다. 세 가지 추가 학습 조건은 각각 3천만 유효 전이 이상으로 처음부터 학습한다. 첫 에피소드의 결과가 기록 유지와 초기화 간에 동일한지 검사한다. 비용과 예산이 정의되지 않아 비용과 위반율은 NA다.

| 조건 | 정책과 V가 받는 64 또는 128차원 입력 | 의미 |
|---|---|---|
| A · direct | tanh(h) | 직접 경로 |
| A+IP · direct_ip | tanh(h) | 상호작용 예측 보조 학습 포함 |
| B · fm | tanh(z) | 주 실험 |
| B16 · fm_mix16 | B와 동일한 모델, 매 구간 16개 z | 추론 시 행동분포 평균 |
| C · fm_skip | [tanh(h), tanh(z)] | 두 경로를 모두 사용 |
| D · noise_skip | [tanh(h), tanh(ε)] | 독립 표준정규 잡음으로 추가 입력 폭 통제 |
| E · detach_skip | [tanh(h), stopgrad(tanh(z))] | 정책·V에서 FM 경로로 가는 미분만 차단 |

C·D·E 모두 동일하게 실제 z에 FM과 IP 보조 손실을 준다. D의 actor에는 독립 잡음이 들어가며 실제 z는 전달되지 않는다. E의 Transformer는 h 직접 경로와 보조 손실을 통해 계속 업데이트된다. D는 z의 주변 분포 전체를 맞추지 않는다. 세 조건 모두 XLand의 공유 Transformer를 사용한다. DarkPoint의 별도 두 Transformer 구조나 SCARED 학습기를 그대로 재현한 실험은 아니다.

B16은 구간마다 첫 표본의 난수를 B와 공유하고 표본 15개를 추가한다. 매 스텝 여섯 행동에 대한 확률을 표본 간에 평균한 뒤 한 행동을 추출한다.

$$
\bar\pi(a\mid o,H)=\frac1{16}\sum_{j=1}^{16}\pi(a\mid o,\tanh z_j).
$$

학습 시에는 한 표본만 사용했다. B16은 테스트 시 계산량을 늘린 조건으로, z 평균 또는 후보 중 최고 점수 선택과 다르다. 이 비교만으로 실제 posterior의 다봉성을 입증할 수 없다.

## 재현

```bash
python tools/queue_xland_joint.py --gpus 2 7 --skip-diagnostic
for seed in 42 43 44; do
    python tools/eval_xland_joint.py --arm fm_mix16 --seed "$seed"
done
python tools/report_xland_skip.py
```

## 결과

추가 학습 9개에서 실제 전이 합계 270,553,017개, 실행별 30,002,339~30,162,305개다. B16은 추가 학습 없이 B의 모델을 사용했다. A, A+IP, B는 같은 평가 키로 완료했던 기존 학습이다.

[회차별 그래프](../runs/xland_joint/skip_comparison/curves.html) · [시드별 요약](../runs/xland_joint/skip_comparison/summary.csv) · [누적 지표](../runs/xland_joint/skip_comparison/curves.csv) · [과제별 원자료](../runs/xland_joint/skip_comparison/trials.csv) · [짝지은 차이](../runs/xland_joint/skip_comparison/paired.csv) · [목표 물체별](../runs/xland_joint/skip_comparison/by_goal.csv)

|분할|모델|Return|성공률|누적 Return|첫 5회 평균|마지막 5회 평균|Cost|위반율|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|ID|direct|0.5233|63.23%|10.465|0.5014|0.5309|—|—|
|ID|direct_ip|0.5293|64.05%|10.586|0.5145|0.5337|—|—|
|ID|fm|0.4914|60.01%|9.828|0.4842|0.4899|—|—|
|ID|fm_mix16|0.4970|60.35%|9.939|0.4904|0.4923|—|—|
|ID|fm_skip|0.4897|59.54%|9.794|0.4783|0.4888|—|—|
|ID|noise_skip|0.5052|61.33%|10.105|0.4875|0.5103|—|—|
|ID|detach_skip|0.5040|61.00%|10.080|0.4913|0.5060|—|—|
|OOD|direct|0.2745|39.82%|5.489|0.2677|0.2767|—|—|
|OOD|direct_ip|0.2821|40.48%|5.643|0.2725|0.2870|—|—|
|OOD|fm|0.2502|36.67%|5.004|0.2483|0.2438|—|—|
|OOD|fm_mix16|0.2551|37.18%|5.103|0.2570|0.2533|—|—|
|OOD|fm_skip|0.2312|34.30%|4.623|0.2278|0.2296|—|—|
|OOD|noise_skip|0.2652|38.35%|5.303|0.2539|0.2628|—|—|
|OOD|detach_skip|0.2554|37.07%|5.108|0.2516|0.2479|—|—|

C의 OOD 성공률은 B보다 2.38%p, D보다 4.05%p, E보다 2.77%p 낮았다. 기록을 직접 추가하는 조치만으로 기존 격차가 해소되지 않았다. E의 회복은 공동 최적화의 영향과 부합하지만, 이 결과로 손실 간 gradient 충돌을 직접 측정한 것은 아니다. FM 코드 단독의 우위도 확인되지 않았다. B16과 B 간 성공률 차이의 과제별 95% 구간은 ID와 OOD 모두 0을 포함한다. 구간은 시드별 차이를 평균한 뒤 과제 단위로 복원추출했으며 학습 시드 간 변동을 별도 모델링하지 않았다.

