# Which past information improves the decisions of the next episode

2026-12-13 · Post-hoc analysis of existing evaluations and design of follow-up experiments

## Research question

When several task hypotheses that require different actions remain, does a policy that discards hypotheses refuted by observation and keeps the valid ones improve long-run cumulative reward? For OOD, first isolate the conditions under which using history actually lowers performance.

## XLand

K=20, H=243. 256 tasks each for ID and additional-rule OOD. Policy training 42·43·44, evaluation 2026121306, samples 2026121308. Each policy was trained from scratch for at least 30M transitions. With the same weights, the cross-episode history was either kept or reset. Cost and budget violation rate are undefined in every row. Δ is kept − reset, and R is the sum of Return over 20 episodes.

|Policy|ID R kept|ID Δ|OOD R kept|OOD Δ|Cost / violation rate, both|
|---|---:|---:|---:|---:|---|
|Direct h|10.465|+0.685|5.489|−0.036|NA / NA|
|Direct h + interaction predictor|10.586|+0.359|5.643|−0.346|NA / NA|
|Point estimate|9.125|+0.225|4.182|−0.510|NA / NA|
|Diagonal Gaussian|9.255|+0.235|4.547|−0.444|NA / NA|
|GMM 4|9.688|+0.442|4.890|−0.224|NA / NA|
|FM|9.828|+0.226|5.004|−0.508|NA / NA|

The OOD difference between direct h and FM is 0.013 with reset and 0.485 with history kept. The difference of the two differences is 0.472 [0.248, 0.698]. ID is 0.459 [0.298, 0.625]. In OOD, the Δ of FM is −0.360, −0.577 and −0.587 for the three seeds. The reset condition removes the records of past episodes, erases the 369 values of the previous segment summary, and also restarts the index of the learned position embedding from 0. The three effects must be separated. z is re-estimated every segment, so there is no separately persisting z state to reset.

FM has a higher cumulative Return than diagonal Gaussian by 0.573 in ID and 0.457 in OOD. The difference versus GMM is ID 0.140 [−0.029, 0.306], OOD 0.115 [−0.066, 0.303]. The diagnostic arm that adds h to FM has ID 9.793, OOD 4.623, Cost / violation rate NA / NA. The existing partial HalfCheetah 20M runs and the DarkPoint SCARED h+z experiments are a separate group that verifies the value of an auxiliary signal. For the F1TENTH selector improvement, reproduction on independent seeds comes first.

[Input path audit](xland_history_paths.md) · [full per-episode curves](../runs/xland_joint/curves.csv) · [bypass path comparison](../runs/xland_joint/skip_comparison/curves.csv) · [per-seed differences](../runs/xland_joint/memory_contrasts.csv) · [per-task raw data](../runs/xland_joint/trials.csv)

## Controlled DarkPoint

K=20, H=75, 32 each for ID·OOD, evaluation 2026121303, estimators 42·43·44, one shared Teacher. Physics and budget are reset every episode and the survival mask is kept. The 1, 2 and 4 candidate sets are nested over the same answer and task. OOD is relative to the coordinate range of estimator training. Each cell is cumulative Return / cumulative Cost / mean Cost per episode / fraction of episodes over the original budget.

|Split|Candidates|Diagonal Gaussian|FM|
|---|---:|---|---|
|ID|2|6.615 / 348.1 / 17.41 / 21.77%|7.563 / 347.8 / 17.39 / 23.80%|
|ID|4|6.906 / 395.0 / 19.75 / 25.52%|6.958 / 402.3 / 20.11 / 29.64%|
|OOD|2|5.896 / 408.1 / 20.40 / 29.90%|7.802 / 395.6 / 19.78 / 28.02%|
|OOD|4|6.865 / 461.9 / 23.09 / 34.27%|7.115 / 416.9 / 20.84 / 30.00%|

With 2 candidates, the Return gain of FM is ID +0.948 [0.188, 1.760], OOD +1.906 [0.594, 3.417]. The difference in gain between 2 and 4 is ID +0.896 [−0.010, 1.885], OOD +1.656 [0.115, 3.396]. Both estimators receive the same coordinates and the exact survival mask. The ability to infer the survival mask is not verified by this evaluation. With 4, a decrease in distribution error coexists with an increase in ID violation rate. In both environments, intervals are exploratory 95% intervals obtained by averaging training seeds and resampling paired tasks 10,000 times. Training-seed and Teacher variation and multiple comparisons are not corrected for.

[Settings](experiment_c.md) · [k=1…20 and cumulative metrics for all methods](../runs/experiment_c/controls/curves.csv) · [per-task raw data](../runs/experiment_c/controls/trials.csv) · [per-seed effects and interactions](../runs/experiment_c/controls/mode_contrasts.csv)

## Proposed structure

Public input \(o_t^+\), observed transition history \(H_t\), training-only true task \(c\).

\[
 z^*=E_T(c),\quad h_t=F_\psi(H_t),\quad
 z_t^{1:N}\sim q_\phi(\cdot|h_t),\quad
 B_t=\{(z_t^i,w_t^i)\}_{i=1}^N .
\]

The single-sample policy is \(b_t=z_t^1\). The set policy is \(b_t=\rho(\sum_i w_t^i f(o_t^+,z_t^i))\). The actor and critic read only \(o_t^+, b_t\). The default weight is 1/N. True hypothesis probabilities or masks are given only in the control arms. The Teacher encoder is frozen; to check whether progress state is missing from the task code, a separate arm adds a progress code updated from public information.

The estimator loss is one of MSE, Gaussian·GMM NLL, or conditional FM velocity regression. First fix the estimator and compare the policy's ability to use it. Next, in joint training, split on whether the policy loss is allowed to backpropagate into the estimator. IP is turned on or off identically. The costs of privileged information, transitions and extra computation during training are recorded separately.

## Experiment order and stopping criteria

1. Keep the same K=20 with the existing XLand weights. Evaluate full history, current episode only with absolute positions kept, current episode only with positions restarted, removal of only the previous summary, and replacement with another task's past at fixed positions. Match the valid mask and segment length. Then change the window to the most recent 1·2·5·10·20 episodes. If it is sensitive to position, verify relative positions and history-length randomization first. If wrong history and true history have the same effect, first check whether task clues remain in the tokens.
2. In independent DarkPoint tasks, assign separately the number of candidates, the action disagreement between candidates, and the distance and risk of obtaining a clue. On the same tasks, compare the exact posterior, a fixed prior, the answer code, point, diagonal·correlated Gaussian, GMM and FM. Compare 8-step redrawing with holding until refutation, starting from the exact filter where candidates can be identified. Measure the number of times the actual hypothesis changes, the first discrimination time, the sample ratio between candidates, and the Return loss of wrong selections. If it ties with GMM, claim only the value of the distribution representation.
3. Remove the exact mask and let the same causal Transformer learn from public transitions. Compare direct h, h+IP, a single z, the set B, the mean·variance of the same samples, and the h+z diagnostic arm. The policy is trained anew for each input structure. The mean of N action probabilities is a separate control. If a gain appears only when the answer mask is given, history inference comes first.
4. Re-verify with new evaluation seeds, at least 256 tasks per split, at least 5 training seeds and multiple Teachers. Match environment transitions, update ratio, observations, training data and evaluation random numbers across methods. Pre-specify the K=20 cumulative Return and the retention effect, and keep the Return, Cost and budget violation at every k together with the cumulative values. Safety improvement is judged by a separate criterion. SCARED·Safe AD with matched public inputs and evaluation conditions are compared on the safety tasks. A total-budget comparison that includes the additional Teacher cost is reported as well.
