# Physical context c16, encoded latent z8, and direct latent flow matching

The physical input `c` and the policy latent `z` are different objects.

```text
Training labels:
  actual DR parameters8 + current vehicle features8 = c16
                    frozen Teacher encoder E
                              ↓
                             z8

Deployment:
  observable history50×18 + current98 + nominal adapter estimate8
                              ↓ condition
  Gaussian noise8 → conditional FM → sampled z8 → frozen motor π(o,z)
                                         ↓
                         existing context-conditioned scalar Q
```

One encoder maps `c16 → 256 ELU → 128 ELU → 8 tanh`. There is no separate
state-latent branch and no16D latent. The motor input remains current98+z8=106,
the history adapter still outputs8, and both existing Q networks retain1008
inputs. Physical DR still randomizes only the original8 parameters.

## Physical inputs

The first8 coordinates are the existing normalized DR factors: mass, yaw
inertia, steering time constant, maximum acceleration and four tire coefficients.
The remaining8 encode:

1. Actual steering angle, rather than the requested steering command.
2. Body longitudinal velocity.
3. Body lateral velocity.
4. Yaw rate.
5. Front wheel angular speed.
6. Rear wheel angular speed.
7. Front longitudinal tire slip ratio.
8. Rear longitudinal tire slip ratio.

Scaling uses fixed nominal vehicle constants. Slip ratios use the simulator's
wheel-frame velocity formula and0.1m/s denominator guard, followed by
`asinh(slip)/asinh(5)` scaling without clipping true labels. The two slip features
are derived from the six vehicle-state coordinates; they do not add independent
degrees of freedom. Some vehicle features are already observed by the actor.
Increasing this feature count does not establish a multimodal posterior.

The Teacher and its Q receive the actual **pre-action** context while training.
The deployed Student and selector receive no true `c`, simulator state, or
future transition. The Student predicts `z8` from its causal observation/action
history. Independent DR-only cross-context exploration is disabled in both
comparison arms: constructing c16 proposals from the true hidden state would
otherwise leak privileged information into a Student.

## FM labels and loss

After Teacher training, its encoder and motor are frozen. After Student
training, the adapter and the two reused Q networks are also frozen. The data
collector records `(h_t,o_t,c_t,z_t=stop_gradient(E_frozen(c_t)))`. It independently
recomputes saved z targets from saved c and checks equality. Whole physical
worlds, including their overlapping histories, belong to one split only.
Condition normalization uses training worlds only. OOD data never trains FM.

For `ε∼N(0,σ₀²I8)` and `t∼Uniform[0,1]`:

```text
x_t = (1-t)ε + t z_target
L_FM = mean ||v_phi(x_t,t | h,o,nominal_z) - (z_target-ε)||²
```

Only flow parameters are differentiated. Sampled FM outputs are already z8;
they go directly to the motor and Q. **They are never encoded again.** This
implementation lives in `src/icrl_bench/adaptation/latent_flow.py`; the older
`fit_flow.py` intentionally remains a separate, theta-targeted legacy workflow.

Training labels lie in the frozen encoder image. A learned flow plus coordinate
box projection does not mathematically guarantee that every generated point
belongs to that image. The evaluator logs the unprojected out-of-box fraction;
no context bank or nearest-bank projection is used.

## Matched comparison

`tools/run_context_comparison.py` creates a frozen source/config snapshot and a
bounded local V100 queue for three model families:

| Setting | Baseline | New physical context |
|---|---|---|
| Raw c | DR8 | DR8+vehicle8=16 |
| Encoded z |8|8|
| Teacher initialization | Existing Cost20 Teacher | Same Teacher;8 new encoder input rows start0 |
| Additional Teacher updates |48|48|
| Student chunks |102|102|
| Teacher/Student physical sampler | Same frozen final Cost20 proposal per family | Same proposal |
| FM collection | Uniform ID box | Same box and physical seeds |
| FM target | Frozen E(c8) | Frozen E(c16) |
| FM updates |32768|32768|

The encoder expansion initially preserves the original actor and Q predictions.
Teacher and Student optimizer moments restart in both arms. DR bounds, budget0,
motor noise scale, command delay and sensor noise follow the saved recipe.

Nominal RMA, unselected FM, best-of5 FM, and best-of20 FM are evaluated
separately on ID and pure OOD-shell scenarios, each with128 worlds per family
and6144 action steps. Candidate policies and world hypotheses use the same20
sampled z vectors; action selection minimizes the maximum predicted collision
Q over those hypotheses. The Q is the Student's existing scalar cost Q; there
is no new ensemble, world model, or separate selection-Q training.

Both new arms use direct-z FM. Historical theta-space FM results must retain
their original label and cannot establish the performance of direct-z FM.

## Audit of the previous explanation

The previous experimental collector saved both `theta` and `target_z`.
In `runs/RMA_FM_onpolicy_data_20261119/cost20/code/matched_fit_v1.py`, the point
model used `target_z`, while the FM branch interpolated noise and `theta` and
matched the velocity toward `theta`. An encoder-Jacobian auxiliary term changed
the loss metric but did not change the generated variable into z. Its evaluator
then encoded the sampled theta. Describing that FM as directly learning z was
incorrect.
