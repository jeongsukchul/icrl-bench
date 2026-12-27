# ICML 2027 research plan · When are multiple task hypotheses needed?

2026-12-14 · Experiment design review. No new training was run.

**When Does Task Uncertainty Matter for In-Context Reinforcement Learning?**

**Claim to verify**  When tasks compatible with the same observation history require different actions, keeping the possible task hypotheses can reduce trial and error before the first success. Once evidence accumulates and the actions agree, consistency of execution matters more. With a safety constraint, we verify whether the gain holds at the same violation rate.

## 1. Starting point

For an agent that does not know whether the goal is on the left or the right, the mean position may not be a reachable goal. Conversely, if both goals require passing through the same door, there is little reason to tell them apart in front of the door. After checking the left, the fact that no reward was received there must also be reflected in the next action. In this example, the number of possible goals, the difference in the action needed right now, and the ability to use evidence are different things.

[Full curves and paired estimates](icml2027_curves.md) · [reproduction script](../tools/icml27_darkpoint_audit.py) · [controlled environment](../src/icrl_bench/pipelines/controlled.py) · [general environment](../src/icrl_bench/pipelines/crax_posterior.py)

### Current evidence

Controlled DarkPoint matches the true goal, budget and action noise and changes only the number of initial candidates M to 1, 2 or 4. The hazard zones are fixed and common. The estimator is given the possible coordinates and the candidates not ruled out by each physics check. One of them is the true goal. M is the number of initial hypotheses; the number of modes of the learned z must be checked separately. Estimators 45–49, one shared Teacher, evaluation 2026121311, 256 tasks each for ID and OOD. In OOD the absolute coordinate values move from the training range [0.55,0.88] to [0.94,1.16]. The OOD performance of the Teacher itself is not verified.

K=20, H=75, mask kept within a task. Per estimator 3,000 updates × 256, 16 fixed noises, 16 FM Euler steps, one sample selected every 8 steps and at episode start. Each cell is ΣReturn / ΣCost / mean Cost / episode violation rate.

|Split|M|Diagonal Gaussian|FM|
|---|---:|---:|---:|
|ID|1|10.84 / 326.71 / 16.34 / 23.20%|10.58 / 341.91 / 17.10 / 24.17%|
|ID|2|9.14 / 373.55 / 18.68 / 26.42%|10.10 / 362.93 / 18.15 / 25.73%|
|ID|4|8.90 / 418.38 / 20.92 / 30.55%|9.70 / 384.74 / 19.24 / 27.58%|
|OOD|1|8.44 / 350.03 / 17.50 / 22.06%|8.16 / 376.87 / 18.84 / 24.15%|
|OOD|2|5.70 / 433.45 / 21.67 / 30.68%|7.59 / 401.16 / 20.06 / 26.43%|
|OOD|4|6.24 / 490.48 / 24.52 / 33.98%|7.09 / 436.23 / 21.81 / 29.01%|

Let Δᵐ be the cumulative Return difference between FM and diagonal Gaussian at M=m; then Δ²−Δ¹ is ID +1.22 [0.83,1.64], OOD +2.17 [1.67,2.69]. Δ⁴−Δ¹ is positive too. In OOD, Δ² is larger than Δ⁴. The explanation that the gain increases monotonically with the number of candidates does not hold. M=1 is a degenerate distribution that knows the true value, and a continuous unimodal control is additionally needed. Estimator seeds were averaged and tasks were resampled 10,000 times. These are exploratory 95% intervals and do not include Teacher or training seed variation or multiple comparisons.

The number of failed episodes before the first success, W, is K if the goal is never reached, and the number of failures after the first success, L, is 0 if it is never reached. An episode success scores 1, so ΣR=K−W−L. At OOD M=2, going from Gaussian → FM, W goes 9.83 → 5.16 and L goes 4.48 → 7.25. The fraction of tasks that succeeded at least once goes 67.50% → 88.52%. Tasks that succeed early also have more chances to fail afterwards. The difference in L cannot be read as a causal effect on execution ability. The answer can be known by elimination alone even before the first success, so the first identification time and the first reach time are recorded separately.

### Remaining problems in general DarkPoint

[Existing experiment design](paired_darkpoint.md). Training 42, evaluation 2026121001, the same 32 tasks per split, K=20, H=75, history kept within a task. 30M accounting basis, 27,000,600 Student transitions. The placement bias α changes from −0.5 in ID to +0.5 in OOD. Both the goal and the hazard zones change. h is the history representation and z is the task representation. The order within each cell is as above.

|Input|ID|OOD|
|---|---:|---:|
|h|13.50 / 139.34 / 6.97 / 8.59%|7.16 / 96.81 / 4.84 / 8.75%|
|h + FM|15.50 / 110.34 / 5.52 / 8.44%|10.66 / 116.47 / 5.82 / 10.00%|
|Public observation + FM|5.94 / 374.84 / 18.74 / 31.56%|5.75 / 230.88 / 11.54 / 24.22%|
|Public observation + Gaussian|8.00 / 242.69 / 12.13 / 18.59%|4.34 / 280.75 / 14.04 / 25.31%|

The OOD gain of h + FM comes with an increase in violations. Depending on whether the h path exists, the way public observations are processed and the input width also changed. These results alone cannot decide the necessity of h, superiority over the original SCARED, or the sufficiency of z. In the general environment there may be a problem of committing, with a single sample, even to the unobserved hazard zones that have to be estimated.

## 2. What prior work already explains

|Prior work|What it already covers|The distinction we need|
|---|---|---|
|[PEARL](https://proceedings.mlr.press/v97/rakelly19a.html), [VariBAD](https://arxiv.org/abs/1910.08348), [TIGR](https://arxiv.org/abs/2108.03718)|Probabilistic task representation, uncertainty-conditioned policy, GMM task inference|Separate the limits of distribution expressiveness from the control gain under the same information|
|[DREAM](https://ezliu.github.io/dream/), [ASTEROID](https://arxiv.org/abs/2610.30105)|Separation of exploration and execution, exploration learning using Student-collected context and a privileged expert|Experiments that change action conflict under the same context, and interventions after evidence elimination|
|[Is ICRL a Posterior Sampler?](https://arxiv.org/abs/2610.28977)|Statistical tests of the Bayesian properties of the DPT family on bandits|Directly verify how reach and violation change when the estimated distribution is fed to the policy|
|[Particle Belief Representations](https://arxiv.org/abs/2611.29884), [Control Latents via Conditional FM](https://arxiv.org/abs/2608.23887)|Comparison of representations that pass a particle distribution to the policy, recovery of a physics-model distribution from control latents|Estimate the Teacher latent from history and measure the information lost when executing a single sample|
|[SCARED](https://proceedings.mlr.press/v306/moeini26a.html), [Safe AD follow-up](https://arxiv.org/abs/2611.21524), [Latent Q-Barrier](https://arxiv.org/abs/2605.25267)|Budget-constrained adaptation, budget-aware exploration and execution demonstrations, risk evaluation of candidate actions|Separate hypothesis selection from the action safety check and evaluate at the same violation rate|

It is therefore hard to claim novelty for any one of using FM, a privileged teacher, two-stage exploration, or safe control through a latent. The closest comparisons are GMM and per-task discrete posterior sampling. With four known candidates, exact discrete samples are simple and strong. The practical value of FM must be demonstrated on continuous tasks where no candidate list is given.

## 3. Algorithm to verify

Let θ be the task, x the public observation and remaining budget, H the history of complete transitions, z*=E(θ) the frozen Teacher code, and h=T(H) the history Transformer. In the main experiment, the actor and critic are allowed only x and z. Experiments that connect h directly are marked separately.

1. Train the point estimate, Gaussian, GMM and FM on the same Teacher data and history. FM minimizes E‖v(zᵤ,u,h)−(z*−ε)‖² with ε∼N(0,I), u∼U[0,1], zᵤ=(1−u)ε+uz*. Measure separately the probability placed on hypotheses that public information can rule out and the probability near the true goal.
2. At the same x, obtain the Teacher mean action aᵢ and weight wᵢ of each candidate zᵢ. D=Σᵢwᵢ‖aᵢ−Σⱼwⱼaⱼ‖². The controlled experiment uses the true conditional weights, and the general experiment uses estimated weights. The true goal is not used for execution. The mean action is used only for diagnosis. D is the action disagreement among Teachers; the value of the optimal exploratory action must be verified separately.
3. If the candidates conflict, draw one hypothesis and hold it briefly until public evidence refutes it. If the actions agree, fix a representative sample. The representative sample is the actual candidate closest to the mean action. The controlled experiment uses the exact elimination bits. In the general experiment, switching is decided by the observed reward and cost prediction errors calibrated on a separate validation set. A posterior estimated from some evidence is not multiplied again by the likelihood of the same history.
4. If the actions are similar, the choice of sample may matter little. Fixed period, random switching, uncertainty only, and evidence only are matched to the same switching frequency. If the rule does not improve on these, the selection rule is dropped from the contributions.

## 4. Experiment order and verdict criteria

|Order|Factor changed and conditions fixed|What conclusion can be drawn|
|---|---|---|
|A. Distribution control|Under the current matched condition: GMM with 2 and 4 components, a full Gaussian with exact moments, exact discrete sampling, and Gaussian projected to the nearest valid z. Teacher, coordinates, noise and refresh period are shared. Add a unimodal continuous condition|If projection alone recovers the gain, leaving the valid support is a candidate cause. If GMM ties, no FM-specific contribution is claimed.|
|B. Separating exploration and execution|An experiment where every method uses the same exact code as soon as one candidate remains. Separately, swap only the estimator at a common saved state with the same remaining time. Separate before and after the actual success and elimination|Check whether the first-reach gain remains under common execution. Simple conditional means after the context has diverged are excluded from causal comparison.|
|C. Manipulating action conflict|M=2 with the same true goal and only the alternative goal changed; match distance, budget, risk exposure and initial pose. Build pairs with small and large D using a Teacher fixed on separate data. Report continuous D as well.|The main statistic is the difference in differences of Return between methods at high D and low D. If D does not explain it, withdraw the action-conflict claim.|
|D. History inference|Exact mask → per-candidate probabilities learned from the public observation history → general DarkPoint without a candidate list. Compare with and without zero-reward visit evidence. Privileged inputs are used only as training labels and for diagnosis.|If it improves only with the mask, inference is the bottleneck. If it stays low even when given the true z, fix policy training and the input path first.|
|E. Full training|Compare h, z, h+z, h+z shuffled across tasks, and the true z with a common x and the same width. Use the same Student SCARED, plus a full-budget SCARED, Safe AD and an ASTEROID-style imitation baseline.|If only h+z works, narrow the scope to the value of an auxiliary representation. If there is no gain at the same safety level, drop the safety improvement claim.|

A and B are done first with frozen policies and no new RL training. GMM estimator training is needed. In C, check whether D matters for actual decisions by running short branch rollouts with each candidate from a common prefix. Do not run long training of every combination before D and E. Deep Sets is excluded. Other environments are on hold. To later make a general ICRL claim, add tasks with a different structure after separate approval. For example, in a hidden-destination maze with the risk cost turned off, comparing a common corridor with an immediate fork lets the safety objective and action conflict be manipulated independently.

## 5. Comparison protocol and paper structure

- Separate the existing exploratory tasks from the final evaluation tasks. The final experiment starts with 3 independent Teacher·Student combinations; at least 5 for the key contrasts and at least 256 new tasks per split are recommended. Pair tasks, placements, noise and budgets within the same seed, and report per-seed differences and the uncertainty over both seeds and tasks.
- The general experiment reports both the 30M total new transitions basis and the fixed Student transitions basis. Separate Teacher preparation, demonstrations, Student transitions, number of optimization steps, UTD, inference NFE and wall time. Guarantee the baselines the full budget they can use.
- Select settings at a pre-specified validation violation-rate limit and verify on unused ID/OOD. If there is no common violation-rate range, withhold the verdict on which is better. The mean-cost constraint and the episode budget exceedance rate are separate metrics.
- K=20, H=75, history kept within a task. Show per-k R, C and violation rate together with ΣR, ΣC, mean C and the fraction of episodes over budget. Also present the first reach time and the cumulative cost before the first success.
- Figure 1 is an example of the same number of candidates with different action conflict, Figure 2 the interaction by M and D, Figure 3 the first identification and reach and the switch to common execution, and Figure 4 adaptation curves based on actual history and the Return–violation rate comparison.

**Assessment**  The strongest current result is that initial ambiguity and the type of estimator interact when exact candidate information is given. The paper succeeds or fails on a strong mixture-distribution control, an action-conflict intervention, and reproduction on actual history.
