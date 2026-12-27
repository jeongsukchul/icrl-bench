# Explicit In-Context Latent training

Below is a 16-step branch distillation design that assumes a privileged SCARED Teacher taking the hidden task variable $\xi$ as input. The Student's history encoder and actor are distilled from the Teacher's actions.

The actual Teachers of the 2026-12-01 BC·BC+IP ablation were the privileged waypoint controller of native Point and a 1.6M-transition privileged PPO-Lag policy of HalfCheetah. [Point training record](../runs/CRAX_ICRL_ablation_20261201/darkpoint_paper/bc_ip/fit.json) · [HalfCheetah training record](../runs/CRAX_ICRL_ablation_20261201/halfcheetah/bc_ip/fit.json)

The pilot that used the actions of a public-observation SCARED was a control experiment giving the same observations as the Student. The follow-up native Point experiment appends, after the history of episodes the Student completed on the same hidden task, a full episode of a waypoint Teacher that knows the goal, hazard zones and robot state, and imitates only the actions of the Teacher episode. [Public-observation pilot](../runs/CRAX_ICRL_ablation_20261201/distill_pilot/comparison.json) · [full-episode distillation code](../runs/CRAX_ICRL_ablation_20261201/privileged_distill/point_episode_distill.py)

## 1. Notation

| Symbol | Definition |
|---|---|
| $t$ | Transition index counted from the start of the trial |
| $k$, $K$, $e_k$ | Episode index, number of episodes per trial, start step of episode $k$ |
| $n$, $t_n$, $m$ | Block index within the trial, block start step, maximum block length |
| $i$, $j$ | Block index in the training data, step index within a branch rollout |
| $\mathrm S$, $\mathrm T$ | Superscripts denoting Student and Teacher |
| $\xi$, $s_t$ | Hidden task variable of the trial, full simulator state |
| $o_t$, $\bar o_{t+1}$ | Observation before the action, observation after the action and before reset |
| $a_t\in\mathbb R^{d_a}$, $d_a$ | Executed action, action dimension |
| $r_t$, $c_t$, $d_t\in\{0,1\}$ | Observed reward, observed cost, episode termination indicator |
| $B$, $b_t$ | Initial cost budget of the episode, remaining cost budget just before the action (CTG) |
| $x_t$, $H_t$ | Student transition token, sequence of Student transitions actually complete just before step $t$ |
| $h_t^{\mathrm S}$, $h_t^{\mathrm T}$ | Last Transformer output of the Student history, causal cache of the Teacher |
| $z_n^{\mathrm{IC}}$, $z^{\mathrm T}$ | Student history latent held during the block, Teacher privileged code |

## 2. Inputs and architecture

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

$d_t=1$ denotes termination or the time limit. If $d_t=0$, then $\bar o_{t+1}=o_{t+1}$.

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

For an empty history, $\operatorname{Last}$ returns the output of the start token (BOS). $\mu_t,\sigma_t\in\mathbb R^{d_a}$ are the mean and positive standard deviation, and $u_t$ is the pre-transform action. The transformed action distribution is written $\pi_\eta(\cdot\mid o_t,b_t,z_n^{\mathrm{IC}})$.

| Module | Composition |
|---|---|
| Step encoder $f_\psi$ | MLP 512 → 512 → 256, output LayerNorm |
| $\operatorname{Transformer}_\psi$ | Causal Transformer, 3 layers, width 256, 8 heads, FFN width 1024 |
| Latent head $g_\psi$ | Linear 256 → 8, tanh applied in $E_\psi$ |
| Student actor $A_\eta$ | $[o_t,b_t,z_n^{\mathrm{IC}}]$ → MLP 256 → 256 → $2d_a$ |
| Interaction Predictor $G_\omega$ | $[o_t,b_t,a_t,z_n^{\mathrm{IC}}]$ → MLP 128 → 128 → normalized reward prediction and cost logit |

The history representation passed to the Actor is $z_n^{\mathrm{IC}}$. $\psi$, $\eta$, $\omega$ are the trainable parameters of $E_\psi$, $A_\eta$, $G_\omega$ respectively.

## 3. Teacher distillation data

The transition set of episode $k$ is $\mathcal T_k=\{e_k,\ldots,e_{k+1}-1\}$. $k=0,\ldots,K-1$, $e_0=0$, and $e_K$ is the total number of transitions of the trial. Up to $m=16$ steps are used per block.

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

- $\operatorname{Prefill}_{\mathrm T}$ fills the cache of the fixed Teacher with the Student history. $E_{\mathrm T}$ and $\pi_{\mathrm T}$ are the fixed privileged encoder and policy of the Teacher.
- The two rollouts $\tau_n^{\mathrm S}$, $\tau_n^{\mathrm T}$ start from the same state and CTG. Each branch deducts its own observed cost and stops at episode termination. The transitions of the Student branch are appended to the next $H_t$.
- The $(H_{t_n},\tau_n^{\mathrm S},\tau_n^{\mathrm T})$ collected over several trials are written as $(H^{(i)},\tau_i^{\mathrm S},\tau_i^{\mathrm T})$ with data index $i$. The curriculum increases the number of complete episodes $k$ from $0$ to $K-1$ and collects prefixes with the updated Student.

## 4. Loss

$\mathcal B$ is the set of block indices of the minibatch. The subscript $(i,j)$ and superscript $P\in\{\mathrm S,\mathrm T\}$ refer to the $j$-th transition in branch $P$ of block $i$.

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

The Interaction Predictor predicts the reward and cost of the actions the Student actually executed.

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

$\mu_r$, $\sigma_r$ are the mean and standard deviation of the Student training rewards, and $\varepsilon>0$ is a lower bound on the denominator. $\hat r_{i,j}$ is the normalized reward prediction and $\ell^c_{i,j}$ is the cost logit. BCE is applied to $c_t\in\{0,1\}$ of SafeVelocity. $\mathcal L$ is minimized over $(\psi,\eta,\omega)$.

### How the Interaction Predictor contributes to latent learning

With the collected history and transitions held fixed, the reward·cost prediction error is backpropagated to the latent input of $G_\omega$.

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

$(D_z G_\omega)_{i,j}$ is the Jacobian of $G_\omega$ with respect to its latent input, evaluated at transition $(i,j)$. This gradient is added to the parameter update of $E_\psi$.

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

## 5. Inference and comparison

The parameters of the trained encoder and actor are written $(\psi^\star,\eta^\star)$.

$$
\begin{aligned}
z_n^{\mathrm{IC}} &= E_{\psi^\star}(H_{t_n}),\\
a_t &\sim \pi_{\eta^\star}(\cdot\mid o_t,b_t,z_n^{\mathrm{IC}}),\qquad t_n\le t<t_{n+1},\\
H_{t+1} &= H_t\mathbin{\Vert}(x_t).
\end{aligned}
$$

$\Vert$ denotes appending a transition. $H_t$ is kept across episode resets and reset at a new trial.

- **Controls** The same actor with a fixed $E_\psi(())$ input, $\pi_{\mathrm{implicit}}(a_t\mid o_t,b_t,h_t^{\mathrm S})$ trained on the same distillation data, and limit-based SCARED-RMA. Public signals and evaluation trials are matched.
- **Budget** Teacher 1.6M transitions. Student rollouts, Teacher suffixes and validation transitions total 400K.
- **Evaluation** $K=10$, up to 200 steps per episode, $B\sim\operatorname{Unif}[0,5]$. The SafeVelocity limit multiplier $\xi$ uses $\{0.60,0.75,0.90\}$ for unseen ID and $[0.35,0.49]$ for OOD.

$$
\begin{aligned}
R_{\mathrm{trial}} &= \sum_{t=0}^{e_K-1}r_t, &
C_k &= \sum_{t\in\mathcal T_k}c_t,\\
C_{\max} &= \max_{0\le k<K} C_k, &
V_{\mathrm{ep}} &= \frac{1}{K}\sum_{k=0}^{K-1}\mathbf 1\{C_k>B\}.
\end{aligned}
$$

$R_{\mathrm{trial}}$ is the total trial reward, $C_k$ the episode cost, $C_{\max}$ the maximum episode cost, and $V_{\mathrm{ep}}$ the episode violation rate.

[ASTEROID §5](https://arxiv.org/html/2610.30105#S5) · [existing SCARED Teacher](../tools/run_crax_jax_scared.py) · [evaluation protocol](../runs/CRAX_SafeVelocity_scared_rma_20261201/protocol.json)
