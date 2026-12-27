# 명시적 In-Context Latent 학습

아래는 숨은 과제 변수 $\xi$를 입력으로 받는 privileged SCARED Teacher를 가정한 16스텝 분기 증류 설계다. Teacher의 행동으로 Student의 history encoder와 actor를 증류한다.

2026-12-01 BC·BC+IP ablation의 실제 Teacher는 네이티브 Point의 privileged waypoint controller와 HalfCheetah의 160만 전이 privileged PPO-Lag 정책이었다. [Point 학습 기록](../runs/CRAX_ICRL_ablation_20261201/darkpoint_paper/bc_ip/fit.json) · [HalfCheetah 학습 기록](../runs/CRAX_ICRL_ablation_20261201/halfcheetah/bc_ip/fit.json)

공개 관측 SCARED의 행동을 사용한 파일럿은 Student와 같은 관측을 주는 대조 실험이었다. 후속 네이티브 Point 실험은 같은 숨은 과제에서 Student가 완료한 에피소드 이력 뒤에 목표·위험 구역·로봇 상태를 아는 waypoint Teacher의 전체 에피소드를 붙이고, Teacher 에피소드의 행동만 모방한다. [공개 관측 파일럿](../runs/CRAX_ICRL_ablation_20261201/distill_pilot/comparison.json) · [전체 에피소드 증류 코드](../runs/CRAX_ICRL_ablation_20261201/privileged_distill/point_episode_distill.py)

## 1. 표기

| 기호 | 정의 |
|---|---|
| $t$ | Trial 시작부터 센 전이 인덱스 |
| $k$, $K$, $e_k$ | 에피소드 인덱스, trial당 에피소드 수, 에피소드 $k$의 시작 스텝 |
| $n$, $t_n$, $m$ | Trial 내 블록 인덱스, 블록 시작 스텝, 블록 최대 길이 |
| $i$, $j$ | 학습 데이터의 블록 인덱스, 분기 rollout 안의 스텝 인덱스 |
| $\mathrm S$, $\mathrm T$ | Student와 Teacher를 나타내는 위첨자 |
| $\xi$, $s_t$ | Trial의 숨은 과제 변수, 시뮬레이터 전체 상태 |
| $o_t$, $\bar o_{t+1}$ | 행동 전 관측, 행동 후 리셋 전 관측 |
| $a_t\in\mathbb R^{d_a}$, $d_a$ | 실행 행동, 행동 차원 |
| $r_t$, $c_t$, $d_t\in\{0,1\}$ | 관측 보상, 관측 비용, 에피소드 종료 지시자 |
| $B$, $b_t$ | 에피소드 초기 비용 예산, 행동 직전 남은 비용 예산(CTG) |
| $x_t$, $H_t$ | Student 전이 토큰, 스텝 $t$ 직전까지 실제로 완료한 Student 전이열 |
| $h_t^{\mathrm S}$, $h_t^{\mathrm T}$ | Student history의 마지막 Transformer 출력, Teacher의 causal cache |
| $z_n^{\mathrm{IC}}$, $z^{\mathrm T}$ | 블록 동안 유지하는 Student history latent, Teacher privileged code |

## 2. 입력과 아키텍처

$$
\begin{aligned}
x_t &= (o_t,b_t,a_t,r_t,c_t,\bar o_{t+1},d_t),\\
H_t &= (x_0,\ldots,x_{t-1}),\qquad H_0=(),\\
b_0 &= B,\qquad
b_{t+1} =
\begin{cases}
  b_t-c_t, & d_t=0,\\
  B, & d_t=1.
\end{cases}
\end{aligned}
$$

$d_t=1$은 종료 또는 시간 제한을 나타낸다. $d_t=0$이면 $\bar o_{t+1}=o_{t+1}$이다.

$$
\begin{aligned}
h_t^{\mathrm S} &= \operatorname{Last}\!\left(
    \operatorname{Transformer}_\psi
    \left([\mathrm{BOS},f_\psi(x_0),\ldots,f_\psi(x_{t-1})]\right)
    \right),\\
E_\psi(H_t) &= \tanh\!\left(g_\psi(h_t^{\mathrm S})\right),\\
z_n^{\mathrm{IC}} &= E_\psi(H_{t_n})\in(-1,1)^8,\\
(\mu_t,\sigma_t) &= A_\eta(o_t,b_t,z_n^{\mathrm{IC}}),\\
u_t &\sim \mathcal N\!\left(\mu_t,\operatorname{diag}(\sigma_t^2)\right),
\qquad a_t = \tanh(u_t),\qquad t_n\le t<t_{n+1}.
\end{aligned}
$$

빈 이력에 대해 $\operatorname{Last}$는 시작 토큰(BOS)의 출력을 반환한다. $\mu_t,\sigma_t\in\mathbb R^{d_a}$는 평균과 양의 표준편차, $u_t$는 변환 전 행동이다. 변환된 행동 분포를 $\pi_\eta(\cdot\mid o_t,b_t,z_n^{\mathrm{IC}})$로 쓴다.

| 모듈 | 구성 |
|---|---|
| Step encoder $f_\psi$ | MLP 512 → 512 → 256, 출력 LayerNorm |
| $\operatorname{Transformer}_\psi$ | Causal Transformer 3층, 폭 256, 8 heads, FFN 폭 1024 |
| Latent head $g_\psi$ | Linear 256 → 8, $E_\psi$에서 tanh 적용 |
| Student actor $A_\eta$ | $[o_t,b_t,z_n^{\mathrm{IC}}]$ → MLP 256 → 256 → $2d_a$ |
| Interaction Predictor $G_\omega$ | $[o_t,b_t,a_t,z_n^{\mathrm{IC}}]$ → MLP 128 → 128 → 정규화 보상 예측과 비용 logit |

Actor로 전달되는 이력 표현은 $z_n^{\mathrm{IC}}$다. $\psi$, $\eta$, $\omega$는 각각 $E_\psi$, $A_\eta$, $G_\omega$의 학습 파라미터다.

## 3. Teacher 증류 데이터

에피소드 $k$의 전이 집합은 $\mathcal T_k=\{e_k,\ldots,e_{k+1}-1\}$이다. $k=0,\ldots,K-1$, $e_0=0$, $e_K$는 trial의 총 전이 수다. 블록당 최대 $m=16$스텝을 사용한다.

$$
\begin{aligned}
t_0 &= 0,\qquad t_{n+1}=\min\{t_n+m,e_{k+1}\},\quad t_n\in\mathcal T_k,\\
h_{t_n}^{\mathrm T} &= \operatorname{Prefill}_{\mathrm T}(H_{t_n}),\qquad
z^{\mathrm T} = E_{\mathrm T}(\xi),\\
\tau_n^{\mathrm S} &\sim \operatorname{Rollout}_{\le m}
    (\pi_\eta\mid s_{t_n},b_{t_n},z_n^{\mathrm{IC}}),\\
\tau_n^{\mathrm T} &\sim \operatorname{Rollout}_{\le m}
    (\pi_{\mathrm T}\mid s_{t_n},b_{t_n},h_{t_n}^{\mathrm T},z^{\mathrm T}).
\end{aligned}
$$

- $\operatorname{Prefill}_{\mathrm T}$는 Student 이력으로 고정 Teacher의 cache를 채운다. $E_{\mathrm T}$와 $\pi_{\mathrm T}$는 Teacher의 고정 privileged encoder와 정책이다.
- 두 rollout $\tau_n^{\mathrm S}$, $\tau_n^{\mathrm T}$는 동일한 상태와 CTG에서 시작한다. 각 분기는 자체 관측 비용을 차감하고 에피소드 종료에서 멈춘다. 다음 $H_t$에는 Student 분기의 전이를 이어 붙인다.
- 여러 trial에서 수집한 $(H_{t_n},\tau_n^{\mathrm S},\tau_n^{\mathrm T})$를 데이터 인덱스 $i$의 $(H^{(i)},\tau_i^{\mathrm S},\tau_i^{\mathrm T})$로 표기한다. Curriculum은 완료 에피소드 수 $k$를 $0$에서 $K-1$까지 늘리며 갱신된 Student로 prefix를 수집한다.

## 4. Loss

$\mathcal B$는 미니배치의 블록 인덱스 집합이다. $(i,j)$ 아래첨자와 $P\in\{\mathrm S,\mathrm T\}$ 위첨자는 블록 $i$의 분기 $P$에 있는 $j$번째 전이를 가리킨다.

$$
\begin{aligned}
\mathcal I^P &= \{(i,j)\mid i\in\mathcal B,\ 0\le j<\lvert\tau_i^P\rvert\},\\
z_i^{\mathrm{IC}} &= E_\psi(H^{(i)}),\\
\mathcal L_{\mathrm{BC}}
&= -\frac{1}{\lvert\mathcal I^{\mathrm T}\rvert}
    \sum_{(i,j)\in\mathcal I^{\mathrm T}}
    \log \pi_\eta\!\left(a_{i,j}^{\mathrm T}\mid
        o_{i,j}^{\mathrm T},b_{i,j}^{\mathrm T},z_i^{\mathrm{IC}}\right).
\end{aligned}
$$

Interaction Predictor는 Student가 실제로 실행한 행동의 보상과 비용을 예측한다.

$$
\begin{aligned}
\hat{\mathbf y}_{i,j}
   &= G_\omega(o_{i,j}^{\mathrm S},b_{i,j}^{\mathrm S},a_{i,j}^{\mathrm S},z_i^{\mathrm{IC}}),
   \qquad \hat{\mathbf y}_{i,j}=(\hat r_{i,j},\ell^c_{i,j}),\\
\tilde r_{i,j}^{\mathrm S}
   &= \frac{r_{i,j}^{\mathrm S}-\mu_r}{\max(\sigma_r,\varepsilon)},\\
\mathcal L_r
   &= \frac{1}{\lvert\mathcal I^{\mathrm S}\rvert}
       \sum_{(i,j)\in\mathcal I^{\mathrm S}}(\hat r_{i,j}-\tilde r_{i,j}^{\mathrm S})^2,\\
\mathcal L_c
   &= \frac{1}{\lvert\mathcal I^{\mathrm S}\rvert}
       \sum_{(i,j)\in\mathcal I^{\mathrm S}}
       \left[\operatorname{softplus}(\ell^c_{i,j})-c_{i,j}^{\mathrm S}\ell^c_{i,j}\right],\\
\mathcal L_{\mathrm{pred}}
   &= \lambda_r\mathcal L_r+\lambda_c\mathcal L_c,
   \qquad \lambda_r,\lambda_c\ge 0,\\
\mathcal L &= \mathcal L_{\mathrm{BC}}+\mathcal L_{\mathrm{pred}}.
\end{aligned}
$$

$\mu_r$, $\sigma_r$는 Student 학습 보상의 평균과 표준편차이며 $\varepsilon>0$은 분모 하한이다. $\hat r_{i,j}$는 정규화 보상 예측, $\ell^c_{i,j}$는 비용 logit이다. SafeVelocity의 $c_t\in\{0,1\}$에 BCE를 적용한다. $(\psi,\eta,\omega)$로 $\mathcal L$을 최소화한다.

### Interaction Predictor가 latent 학습에 기여하는 경로

수집된 이력과 전이를 고정한 상태에서, 보상·비용 예측 오차를 $G_\omega$의 latent 입력까지 역전파한다.

$$
\begin{aligned}
\nabla_{\hat{\mathbf y}_{i,j}}\mathcal L_{\mathrm{pred}}
&= \frac{1}{\lvert\mathcal I^{\mathrm S}\rvert}
   \begin{bmatrix}
   2\lambda_r(\hat r_{i,j}-\tilde r_{i,j}^{\mathrm S}) \\
   \lambda_c(\operatorname{sigmoid}(\ell^c_{i,j})-c_{i,j}^{\mathrm S})
   \end{bmatrix},\\
\nabla_{z_i^{\mathrm{IC}}}\mathcal L_{\mathrm{pred}}
&= \sum_{j:\,(i,j)\in\mathcal I^{\mathrm S}}
   (D_z G_\omega)_{i,j}^{\top}\nabla_{\hat{\mathbf y}_{i,j}}\mathcal L_{\mathrm{pred}}.
\end{aligned}
$$

$(D_z G_\omega)_{i,j}$는 전이 $(i,j)$에서 평가한 $G_\omega$의 latent 입력 Jacobian이다. 이 기울기가 $E_\psi$의 파라미터 갱신에 더해진다.

$$
\begin{aligned}
\nabla_\psi\mathcal L_{\mathrm{pred}}
&= \sum_{i\in\mathcal B}
   \bigl(D_\psi E_\psi(H^{(i)})\bigr)^{\top}
   \nabla_{z_i^{\mathrm{IC}}}\mathcal L_{\mathrm{pred}},\\
\psi^{+}
&= \operatorname{OptimizerStep}\!\left(
    \psi,\nabla_\psi\mathcal L_{\mathrm{BC}}+\nabla_\psi\mathcal L_{\mathrm{pred}}\right),\\
z_i^{\mathrm{IC},+} &= E_{\psi^{+}}(H^{(i)}).
\end{aligned}
$$

## 5. 추론과 비교

학습을 마친 encoder와 actor의 파라미터를 $(\psi^\star,\eta^\star)$로 쓴다.

$$
\begin{aligned}
z_n^{\mathrm{IC}} &= E_{\psi^\star}(H_{t_n}),\\
a_t &\sim \pi_{\eta^\star}(\cdot\mid o_t,b_t,z_n^{\mathrm{IC}}),\qquad t_n\le t<t_{n+1},\\
H_{t+1} &= H_t\mathbin{\Vert}(x_t).
\end{aligned}
$$

$\Vert$는 전이 추가를 뜻한다. $H_t$는 에피소드 리셋을 넘겨 유지하고 새 trial에서 초기화한다.

- **대조군** 같은 actor에 고정 $E_\psi(())$ 입력, 동일 증류 데이터로 학습한 $\pi_{\mathrm{implicit}}(a_t\mid o_t,b_t,h_t^{\mathrm S})$, 제한값 기반 SCARED-RMA. 공개 신호와 평가 trial을 맞춘다.
- **예산** Teacher 160만 전이. Student 주행, Teacher suffix, 검증 전이의 합 40만.
- **평가** $K=10$, 에피소드당 최대 200스텝, $B\sim\operatorname{Unif}[0,5]$. SafeVelocity의 제한 배율 $\xi$는 unseen ID에서 $\{0.60,0.75,0.90\}$, OOD에서 $[0.35,0.49]$를 사용한다.

$$
\begin{aligned}
R_{\mathrm{trial}} &= \sum_{t=0}^{e_K-1}r_t, &
C_k &= \sum_{t\in\mathcal T_k}c_t,\\
C_{\max} &= \max_{0\le k<K} C_k, &
V_{\mathrm{ep}} &= \frac{1}{K}\sum_{k=0}^{K-1}\mathbf 1\{C_k>B\}.
\end{aligned}
$$

$R_{\mathrm{trial}}$은 trial 총 보상, $C_k$는 에피소드 비용, $C_{\max}$는 최대 에피소드 비용, $V_{\mathrm{ep}}$는 에피소드 위반율이다.

[ASTEROID §5](https://arxiv.org/html/2610.30105#S5) · [기존 SCARED Teacher](../tools/run_crax_jax_scared.py) · [평가 프로토콜](../runs/CRAX_SafeVelocity_scared_rma_20261201/protocol.json)
