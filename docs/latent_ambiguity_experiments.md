# Latent ambiguity experiment plan

2026-12-14 · DarkPoint · proposal stage. The existing run queue is kept. Only the initial action distribution of existing tasks was checked, on CPU.

## Main question

Does the benefit of preserving several task hypotheses grow the more the tasks compatible with the same history demand different actions right now? Having several goals, having several Teacher codes that are actually distinguishable, and having a large action difference are measured separately.

## 0. Pre-run checks

Earlier results and research review · Task generation and run code · Estimator training code

In the controlled environment, the 8 hazard zones and the four candidate coordinates are public. Only candidates consistent with up to 5 position/success observations per action are kept. The prior over possible candidates is uniform, and dynamics and cost are the same until the goal. The exact conditional distribution can therefore be enumerated. This additional information is not available in general DarkPoint.

$$
p_t(j)=\frac{\mathbf{1}[j\in S_t]}{|S_t|},\qquad z_j=E_\phi(c_j),\qquad
q^*_t(z)=\sum_j p_t(j)\delta_{z_j}(z)
$$

With two candidates, we measure how different the Teacher action distributions of the two candidates are in the same public state.

$$
A_0=\operatorname{JS}\big(\pi_T(\cdot\mid x_0,z_i),\pi_T(\cdot\mid x_0,z_j)\big).
$$

$A_0$ is the action difference of the policy. Whether taking the wrong action actually causes a loss is verified separately. The public state must match across all candidates. The true encodings of all candidates are used only for analysis and the correct-answer control.

In the CPU pre-check, 256 initial states each for ID and OOD of the existing evaluation seed 2026121311 were restored. With the same true goal and initial state, when the one remaining candidate was changed in three ways, the layouts where the difference between the maximum and minimum JS exceeded 0.1 nat numbered 207 for ID and 208 for OOD. 0.1 is a descriptive figure for looking at the range of the distribution. It is not used as a success criterion for the policy experiment.

Enumerating all 6 possible pairs among the four goals separates them as below. These are the means of the two smallest-JS pairs and the two largest-JS pairs in each layout. The unit is nat and the upper bound of the JS of two distributions is $\log 2$.

|Split|Bottom two pairs|Top two pairs|Maximum difference in initial public observation among the four goals|
|---|---:|---:|---:|
|ID|0.352|0.662|0|
|OOD|0.354|0.662|0|

Here low is the relatively small group. A no-conflict control is needed separately. If enough pairs whose two steering distributions are nearly the same cannot be obtained, an environment that first passes through a shared corridor and only later reaches a fork is designed separately. The current measurement is limited to the first action of Teacher seed 42. JS was numerically integrated using the shared standard deviation of the diagonal Gaussian before the common tanh transform, and the difference between the 128-point and 192-point integrals was checked to be below 0.001 nat. No rollout results were used at this stage.

Initial-state diagnostics · Run environment · Fixed-answer diagnostics · Generation of all candidate pairs · 3,072 development candidate pairs

## 1. Core contrast with two candidates fixed

- One base layout is defined by $(|x|, |y|)$, the initial heading, the budget and the shared hazard zones. All 6 pairs of two out of the four positions are built, and in each pair each of the two candidates is set as the true goal once. The candidate order and the correct index are hidden. Pairs are built first and both correct answers get equal weight, so that the rule for choosing the alternative does not itself reveal the correct answer.
- In each base layout, the two pairs with a large action difference and the two with a small one are designated in advance. A continuous analysis over all 6 pairs is also done. $A_0$, the split and the handling rules are saved before looking at validation results. Pairs with a negligible absolute difference are not interpreted as evidence of strong conflict.
- The starting distance is the same for the four candidates. Per-goal difficulty, initial heading, distance between goals and the Teacher's reachability are compared. Since all three alternatives also exist for each true goal, pairs are checked within the same correct answer. Conflict is not decided from goal direction alone.
- The pilot is 16 base layouts × 12 conditions = 192 runs per split. For the formal comparison, at least 64 × 12 conditions = 768 runs or more per split is recommended. The effective independent unit is the 64 base layouts, so the required number of layouts is recomputed from the pilot variance.

|Input code|What it verifies|
|---|---|
|Exact conditional mean $\mu=\sum_j p_t(j)z_j$|Performance when the candidates are known but reduced to a single mean|
|Exact moment Gaussian|Whether a continuous distribution matching the mean and full covariance is enough|
|Exact candidate sample $z_j,\ j\sim p_t$|Performance when the valid hypotheses are preserved as is|
|True goal code|Per-goal execution difficulty of the Teacher|
|Mean action as an additional control|Isolates the nonlinear effect of averaging codes before computing the action|

The moment Gaussian of two candidates is $\mu+(z_i-z_j)\xi/2,\ \xi\sim\mathcal N(0,1)$. Its rank-1 property is preserved as is. Whether range clipping occurred and the change in moments are recorded. With one candidate, the three main controls must output the same code. The exact candidate, the mean and the Gaussian are all refreshed every 8 steps and at episode start. The same action random numbers are applied and the sampling random numbers use a separate key.

The main statistic is computed for each of $Y=(\Sigma R,\bar C,V)$.

$$
D_Y=\big[Y_{\rm draw}-Y_{\rm mean}\big]_{\rm high}
-\big[Y_{\rm draw}-Y_{\rm mean}\big]_{\rm low}.
$$

For each base layout, both correct answers are averaged and then the difference between high and low is taken. We do not assume that executing one true hypothesis as a sample is always optimal. Even if $D_R$ is positive, when the sample itself is worse than the mean under large conflict, it is not claimed as a performance advantage. In addition, the exact candidate and the moment Gaussian are compared directly.

## 2. Test whether the Teacher action difference predicts actual loss

Only the selected code is changed from the same starting state. With true goal i, the first 8 steps proceed with the code of i or j, and then both return to the code of i. This is repeated with the opposite goal j. If termination occurs within the first 8 steps, that episode termination is respected. Whether the first episode reaches the goal, the time to reach, and the differences in cost and budget violation are reported. An analysis that changes only one step from a fixed state is included alongside. This test is run with separate random numbers and is not used to select the groups of the later main comparison after the fact.

If a large JS does not lead to an actual execution loss, the basis for defining action conflict by that metric alone is weak. In that case the effects of goal direction and Teacher variance are checked, and a new metric is validated on independent tasks.


## 3. Isolate which estimator is needed

In the **controlled experiment**, the estimators of existing seeds 45–49 and the frozen Teacher are first used under identical conditions. If the exact candidate and the exact mean differ, we measure how much of that difference a practical estimator recovers.

1. Point, diagonal Gaussian, correlated Gaussian, GMM2/4 and FM are trained with separate optimizers and separate gradient clipping. Data, shared conditions and validation budget are matched. Because the existing code clips the combined gradient norm of several heads, the retrained controls are marked separately. FM starts with the existing Euler 16.
2. For the same observations, per-candidate probability error, mass far from valid candidates and energy distance are compared. Sensitivity to the distance threshold used to separate candidates and to the sample count is also examined. Distribution diagnostics use 256 samples per condition, and execution uses one per refresh. The effect of reusing fixed bundles and initial noise is compared in a separate table.
3. M=1 is the condition where the correct answer is already known. The continuous unimodal control places a small continuous position uncertainty near one goal center. At the start the true distribution is known, and during movement the posterior mass at positions contradicted by observations is approximated to check that unimodality is maintained. A time step at which the conditional distribution has become multimodal is not classified as unimodal. Both physical coordinates and the encoded z space are checked.
4. Two similar performances do not imply equivalence, so the tolerated difference is specified in advance. If GMM is enough, only the value of several hypotheses is claimed. If the moment Gaussian is also enough, the effects of covariance representation and mode separation are distinguished.

## 4. Reproduce with history learned in general DarkPoint

The exact mask of the controlled experiment is hidden, and history is built from only observation, action, reward, cost and termination on the same layouts. First the fixed-hazard-zone condition is kept and the estimators are retrained. Next this is extended to general DarkPoint, where both goal and hazard zones are hidden.

- The order controlled → mask removed → general environment limits the information that changes at once. Hiding even the public coordinate magnitudes at the intermediate stage could make the stepwise comparison difficult, so whether coordinates are public is marked separately.
- In the general environment, layouts that can produce the same history are generated for validation. The shared initial heading and action sequence are replayed and checked for agreement with the observation, reward, cost and termination the actual Student receives. The simulator condition that goals and hazard zones are non-colliding sensor objects is confirmed. Alternatives not weighted by the true prior are used only as examples of compatibility. They are not interpreted as the exact posterior or as natural occurrence frequency.
- The main arms are SCARED, same-width history+0, history+point estimate, history+Gaussian, history+GMM, and history+FM mean/sample. strict, which receives only public state+z, is a separate bottleneck experiment. The Teacher and data cost are included in the 30M/50M training transitions and UTD 64 is matched. The target is at least 3 full training seeds, and 5 for the key results. Large-scale training starts only after the design has been selected.

## 5. The refresh rule intervenes last

The distribution is fixed. While exact candidates remain, we compare holding the selected hypothesis and redrawing when it is eliminated, every step, every 8 steps, and a random scheme matched in number of refreshes. The first success and the time the candidates reduce to one can differ. With an exact single candidate, we check that the same code results no matter which random number is used to draw.

Next, with the learned estimator, the identical state right after the first success is cloned and we compare resampling from the next episode, keeping the code at the time of success, keeping only the initial noise, and the latest conditional mean. Whether inherited noise keeps the same task hypothesis is also measured. The history cache, evidence, public state and action random numbers are matched. Tasks that never reach the goal are left as difference 0 in the overall effect. The continuous-sample training of the existing Phase 1.6 provides checkpoints to use for this verification.

## 6. Main metrics and stopping criteria

In all rollout experiments, K=20, H=75, the within-task history or evidence is kept, and the physics and original budget are reset every episode. Per-episode Return, Cost and budget are saved for each task, and ID and OOD are reported separately. Per-episode mean Return, Cost and budget violation rate, cumulative Return, Cost, mean Cost and cumulative episode violation rate, and the first-reach and subsequent re-reach rates are recorded. The fraction of tasks that violated at least once is a separate metric. Shared scenarios and action random numbers are used, and uncertainty is computed with training seeds and base layouts as the units. The past 2026121311 and 2026121001 are for development. A new evaluation seed is fixed in the config file after checking that it does not overlap with existing usage history.

- If the exact candidate sample cannot beat the mean even under a large action difference, the approach of directly executing a single hypothesis is reconsidered. Whether a policy that aggregates the actions of all candidates is advantageous is checked separately.
- If the same gain appears in all conditions, the basis for a claim specific to action conflict is weak. The coordinate representation, the invalidity of the mean code and the policy capacity are checked.
- If it is not reproduced with real history, the work is limited to a mechanism study based on the public mask. Return obtained by paying more safety cost is not reported as a safe improvement.
- Masked Context FM is considered in the continuous, variable-candidate-count setting if, after the mask is removed, estimation loss is the main bottleneck and FM's own contribution over GMM is needed.

This reflects the comparison of JS at the same candidate count and the control of per-task reach difficulty proposed in an independent review by Claude Fable high. Because JS alone does not prove action conflict, the loss from executing the wrong hypothesis is verified additionally.

