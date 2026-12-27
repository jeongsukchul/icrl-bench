# Past records passed to the policy and the explicit latent

## Scope of the claims

The current observation together with the public goal or budget is written \(o_t^+\). \(h_t\) is the embedding of the past record that the policy can read directly. \(z_t\) is the task code produced by the estimator.

- The **main experiment** uses \(\pi(a_t\mid o_t^+,z_t)\) and verifies the configuration where past information reaches the policy only through the explicit code. This notation does not mean that visual·physics observations are removed as well.
- The **diagnostic experiment** uses \(\pi(a_t\mid o_t^+,h_t,z_t)\) and verifies the effect of adding the task code to a policy that already reads the record. Even if this configuration is better, it is not evidence that a single code is sufficient.
- The **reference model** is \(\pi(a_t\mid o_t^+,h_t)\). There is no supervision on an explicit task code.

Using a Transformer to learn the task code and passing a separate Transformer record to the policy are independent choices. The XLand training code supervises with the auxiliary answer while PPO updates it directly at the same time. So even a z-only result does not guarantee that z holds only task information.

## Tracing existing results

The stored experiment paths are relative to `runs/` of the original project. Even for algorithms with the same name, the per-run config and the actor call site must be checked.

| Experiment | Input the actor received directly | Evidence |
|---|---|---|
| General motor of F1TENTH RMA | Current frame and z | `act_with_latent` in `src/icrl_bench/rma/models.py`. The current frame includes part of the previous input. This does not classify the whole separate Q selector. |
| HalfCheetah FM+IP 10M | Public observation and z | In `CRAX_FM_SCARED_IP_10M_20261205/code/continue_crax_fm_scared_ip.py`, `head_input_size=public_size+code_size`, and no history argument is added to the actor |
| HalfCheetah FM Transformer 20M, conservative control and IP | Public observation, h, z | Both `CRAX_SCARED_FM_TRANSFORMER_20M_20261206/conservative/{control,interaction_predictor}/protocol.json` have `actor_history=true`. Branch checked in `code/eval_crax_conservative_fm.py` |
| Default Direct-z adapter path of multitask PPO-Lag | Public observation and z | The default evaluation call of `CRAX_MULTITASK_20M_20261208/code/tools/run_crax_multitask_posterior.py`, `actor_history=False` in `crax_multitask_posterior.py`, and `action_from_code` in `native_latent_teacher.py`. This does not say whether individual evaluations are complete or how they performed. |
| DarkPoint SCARED latent comparison | h and 0 in the history-only condition, h and z in the FM mean·sample conditions | `CRAX_DARKPOINT_SCARED_LATENT_ABLATION_20261212/PROTOCOL.md` and the actor in `code/tools/run_crax_fm_scared_tilt.py`. history 64-dimensional, z 32-dimensional |
| DarkPoint SCARED FM 30M joint path | h and z | `CRAX_DARKPOINT_SCARED_FM_CONTINUE_30M_20261213/code/tools/run_crax_fm_scared_tilt.py`. The policy and FM are each updated on their own. |
| XLand frozen FM and the existing joint FM | Public view·goal information and z | `tools/eval_xland_posterior.py`, `src/icrl_bench/learners/ppo/xland_joint.py`. h is used only inside the estimator |

## XLand controls

The [default settings](xland_joint.md) are kept: 20 episodes per task, up to 243 steps, 81-step segments, training seeds 42·43·44, evaluation seed 2026121306, latent seed 2026121308, 256 each for ID·OOD. Each of the three additional training conditions is trained from scratch for at least 30M valid transitions. It is checked that the first-episode results are identical between history kept and reset. Cost and budget are undefined, so cost and violation rate are NA.

| Condition | 64- or 128-dimensional input received by the policy and V | Meaning |
|---|---|---|
| A · direct | tanh(h) | Direct path |
| A+IP · direct_ip | tanh(h) | Includes interaction-prediction auxiliary training |
| B · fm | tanh(z) | Main experiment |
| B16 · fm_mix16 | Same model as B, 16 z per segment | Mean of action distributions at inference |
| C · fm_skip | [tanh(h), tanh(z)] | Uses both paths |
| D · noise_skip | [tanh(h), tanh(ε)] | Controls for the extra input width with independent standard normal noise |
| E · detach_skip | [tanh(h), stopgrad(tanh(z))] | Blocks only the gradient from the policy·V into the FM path |

C·D·E all apply the FM and IP auxiliary losses to the actual z in the same way. The actor of D receives independent noise, and the actual z is not passed to it. The Transformer of E keeps being updated through the direct h path and the auxiliary losses. D does not match the full marginal distribution of z. All three conditions use the shared Transformer of XLand. They are not experiments that reproduce the separate two-Transformer structure of DarkPoint or the SCARED learner as is.

B16 shares the random numbers of the first sample with B in every segment and adds 15 samples. At every step, the probabilities over the six actions are averaged across samples and then one action is drawn.

$$
\bar\pi(a\mid o,H)=\frac1{16}\sum_{j=1}^{16}\pi(a\mid o,\tanh z_j).
$$

Only one sample was used in training. B16 is a condition with more test-time computation, and differs from the z mean or from selecting the highest-scoring candidate. This comparison alone cannot demonstrate multimodality of the actual posterior.

## Reproduction

```bash
python tools/queue_xland_joint.py --gpus 2 7 --skip-diagnostic
for seed in 42 43 44; do
    python tools/eval_xland_joint.py --arm fm_mix16 --seed "$seed"
done
python tools/report_xland_skip.py
```

## Results

The 9 additional training runs total 270,553,017 actual transitions, 30,002,339~30,162,305 per run. B16 used the model of B without additional training. A, A+IP and B are existing training runs that were complete with the same evaluation key.

[Per-episode plot](../runs/xland_joint/skip_comparison/curves.html) · [per-seed summary](../runs/xland_joint/skip_comparison/summary.csv) · [cumulative metrics](../runs/xland_joint/skip_comparison/curves.csv) · [per-task raw data](../runs/xland_joint/skip_comparison/trials.csv) · [paired differences](../runs/xland_joint/skip_comparison/paired.csv) · [by goal object](../runs/xland_joint/skip_comparison/by_goal.csv)

|Split|Model|Return|Success rate|Cumulative Return|Mean of first 5 episodes|Mean of last 5 episodes|Cost|Violation rate|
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

The OOD success rate of C was lower than B by 2.38%p, than D by 4.05%p and than E by 2.77%p. Adding the record directly did not by itself close the existing gap. The recovery of E is consistent with an effect of joint optimization, but this result does not directly measure gradient conflict between the losses. No advantage of the FM code alone was confirmed either. The per-task 95% interval of the success-rate difference between B16 and B includes 0 for both ID and OOD. Intervals average the per-seed differences and then resample with replacement at the task level; variation between training seeds is not modeled separately.

