# XLand에서 규칙 표현과 행동의 모호성 검증

[첫 실험](xland_teacher.md)의 분할, PPO 설정, 평가 난수를 사용한다. 학습 시드 42·43·44, 평가 시드 2026121306, ID 256개·OOD 256개·진단 120쌍, H=243, K=20이다. 각 모델은 30,146,560개 전이로 처음부터 학습한다. 평가 정책은 에피소드 간 기억을 유지하지 않는다. 보상만 정의되므로 Cost·예산·위반율은 해당 없음이다.

## 학습 표현

목표와 규칙 인코더는 규칙별 48차원 ReLU 출력을 합산하고 목표의 one-hot 표현과 결합해 tanh를 적용한 z를 출력한다. d는 32 또는 64다. 물체 ID를 직접 복사하는 좌표는 없다. 정책은 각 칸의 종류·색 임베딩 합과 z에서 만든 세 개의 16차원 쿼리 간 내적에 tanh를 적용한다. 여기에 칸 유형 4개와 z를 연결해 actor와 V에 전달한다. Teacher는 학습 중 10% 에피소드에서 규칙을 가린다. 동일 구조의 Goal-only는 항상 규칙을 가린다. 이전 실험과는 관측 처리 방식도 다르므로 구조 내부에서 Teacher와 Goal-only의 차이를 우선 비교한다.

## 규칙 두 개가 가능한 경우

동일 목표·초기 물체를 갖는 두 과제 A와 B를 동일한 초기 배치에서 실행한다. 사전확률은 각각 1/2이다. 각 스텝 양쪽에 **동일한 행동 하나**를 적용한다.

- 혼합 행동은 기존 Teacher 두 행동분포를 산술평균한 분포에서 하나 뽑는다. 실제로 어느 규칙이 맞는지에 따라 행동을 고르지 않는다.
- 공개 정보 대조군은 규칙을 받지 않는 Goal-only 정책에서 행동을 뽑는다.
- 새 Teacher는 첫 조건의 행동을 재생한다. 모든 유효 스텝과 구분 시점이 일치하는지 검사한다.

5×5 관측, 보상, 종료 여부 중 하나라도 처음 달라진 시점에서 비교를 끝낸다. 그 전까지 같은 관측에 두 코드를 대입한 행동분포를 비교한다. 보고할 때 한 쌍의 유효 스텝을 먼저 평균한 뒤 120쌍에 동일 가중치를 준다. 신뢰구간은 학습 시드를 평균한 뒤 쌍을 10,000회 복원추출한다.

고정 배치·두 가설·결정적 전이에서 공통 기록은 1비트, 구분 가능한 기록은 0비트다. K회 동안 한 번이라도 구분했는지 분석자가 누적한다. 정책 자체는 기록을 넘겨받지 않는다. 이는 모든 규칙·미관측 배치를 주변화한 Student의 posterior가 아니다. 쌍 집합은 ID 또는 OOD의 무작위 표본도 아니다.

등확률인 두 코드와 평균·공분산을 일치시킨 Gaussian 사이의 거리는 다음과 같다.

$$
W_2=\frac{\|z_A-z_B\|_2}{2}\sqrt{2-2\sqrt{2/\pi}}.
$$

이는 두 점 가설에서 해석적으로 결정된다. 코드 스케일을 따라가므로 차원 간 우열이나 FM의 성능 이득을 뜻하지 않는다.

## 재현

각 d에 대해 기존 분할 npz를 runs/xland_z32 또는 runs/xland_z64로 복사한다. 학습과 평가에는 동일한 루트 경로를 준다.

```bash
d=32
root=runs/xland_z$d
mkdir -p "$root"
cp runs/xland_teacher/{train,valid,ID,OOD,paired}.npz "$root/"
for arm in teacher goal; do
  for seed in 42 43 44; do
    python tools/train_xland_teacher.py --root "$root" --arm "$arm" --latent-dim "$d" --seed "$seed"
  done
done
python tools/eval_xland_teacher.py --root "$root"
python tools/report_xland_teacher.py --root "$root"
python tools/xland_ambiguity.py
python tools/xland_ambiguity.py --goal-only
python tools/xland_ambiguity.py --root "$root" --dim "$d" --reference runs/xland_teacher
for path in runs/xland_teacher/{ambiguity,public_probe} "$root/matched"; do
  python tools/report_xland_ambiguity.py "$path"
done
```

## 실험 결과

두 차원의 평가 후 `python tools/report_xland_phase.py`로 같은 초기화·행동 난수와 체크포인트 해시를 검증한다. 성공 길이는 성공한 에피소드에서만 평균하며 성공한 과제의 구성 차이가 포함된다.

|분할|표현|조건|Return|성공률|성공 길이|Cost|위반율|
|---|---|---|---:|---:|---:|---:|---:|
|ID|기존|teacher|0.6816|82.88%|47.9|—|—|
|ID|기존|goal|0.5179|64.69%|53.8|—|—|
|ID|기존|masked|0.4763|58.68%|50.8|—|—|
|OOD|기존|teacher|0.4359|60.31%|74.8|—|—|
|OOD|기존|goal|0.3198|46.21%|83.2|—|—|
|OOD|기존|masked|0.2829|40.76%|82.6|—|—|
|paired|기존|teacher|0.8284|94.94%|34.4|—|—|
|paired|기존|goal|0.6290|81.54%|61.7|—|—|
|paired|기존|masked|0.5668|73.51%|61.8|—|—|
|paired|기존|swapped|0.5593|65.32%|38.8|—|—|
|ID|z64|teacher|0.5098|59.91%|40.2|—|—|
|ID|z64|goal|0.5156|63.39%|50.4|—|—|
|ID|z64|masked|0.4556|54.63%|44.8|—|—|
|OOD|z64|teacher|0.3204|42.27%|65.4|—|—|
|OOD|z64|goal|0.3062|43.73%|80.9|—|—|
|OOD|z64|masked|0.2576|35.55%|74.4|—|—|
|paired|z64|teacher|0.6820|81.17%|43.1|—|—|
|paired|z64|goal|0.6317|80.33%|57.7|—|—|
|paired|z64|masked|0.5294|66.03%|53.5|—|—|
|paired|z64|swapped|0.5782|69.98%|46.9|—|—|
|ID|z32|teacher|0.5007|59.48%|42.7|—|—|
|ID|z32|goal|0.4936|60.44%|49.5|—|—|
|ID|z32|masked|0.4445|53.20%|44.4|—|—|
|OOD|z32|teacher|0.3111|41.39%|67.0|—|—|
|OOD|z32|goal|0.2980|41.40%|75.7|—|—|
|OOD|z32|masked|0.2532|34.35%|70.9|—|—|
|paired|z32|teacher|0.6593|78.65%|43.7|—|—|
|paired|z32|goal|0.5887|74.72%|57.3|—|—|
|paired|z32|masked|0.5200|63.90%|50.3|—|—|
|paired|z32|swapped|0.5748|69.51%|46.7|—|—|

[20회 전체 기록](../runs/xland_teacher/phase_curves.csv) · [z32 시드별](../runs/xland_z32/eval-920/summary.csv) · [z64 시드별](../runs/xland_z64/eval-920/summary.csv)

## 같은 기록에서의 규칙 민감도

|행동 생성|평가 표현|최빈 행동 불일치|평균 TV|평균 JS (nat)|TV>0.5 경험 비율|1·5·20회 후 남은 불확실성 (bit)|
|---|---|---:|---:|---:|---:|---:|
|혼합|[기존](../runs/xland_teacher/ambiguity/summary.csv)|25.64%|0.219|0.098|53.94%|0.242 · 0.044 · 0.014|
|혼합|[z32](../runs/xland_z32/matched/summary.csv)|16.36%|0.148|0.048|40.82%|0.242 · 0.044 · 0.014|
|혼합|[z64](../runs/xland_z64/matched/summary.csv)|19.10%|0.168|0.059|42.64%|0.242 · 0.044 · 0.014|
|Goal-only|[기존](../runs/xland_teacher/public_probe/summary.csv)|20.32%|0.177|0.072|54.29%|0.283 · 0.083 · 0.019|

혼합 행동을 재생한 세 조건에서 불확실성은 설계상 같다. TV>0.5 경험 비율은 각 반복의 공통 기록 중 한 번이라도 두 행동분포의 총변동거리가 0.5를 넘은 비율이다.

ID 목표 물체가 없는 172개 과제에서 기존 Teacher의 성공률은 76.62%, z32는 42.15%, z64는 42.41%였다. 새 구조에는 목표와 입력 물체를 직접 대조하는 연산이 없다. 규칙 표현과 물체 대조를 독립적으로 바꾸는 비교가 필요하다. 이 결과만으로 FM의 유리함이나 최적 행동의 다봉성을 판단할 수 없다.

## 규칙 정보가 남아 있는가

`python tools/xland_rule_probe.py`는 규칙 한 개가 있는 학습 과제 31,254개에서 고정된 z로 첫 입력 물체의 종류와 색을 따로 예측하는 ridge 선형 분류기 두 개를 적합한다. 규제 계수는 1이다. 규칙 하나를 가진 미학습 ID 134개에서 두 예측이 모두 맞은 비율은 z32 29.10%, z64 68.66%, 훈련 최빈 종류·색 조합 1.49%다. [시드별 결과](../runs/xland_teacher/linear_probe.csv)

z64에서 물체 정보를 읽어낼 수 있으나 해당 정보를 정책이 효과적으로 이용하는지는 별도 문제다. 이 검사는 두 번째 입력, 변환 결과, 다중 규칙의 순서를 복원할 수 있는지 측정하지 않는다.
