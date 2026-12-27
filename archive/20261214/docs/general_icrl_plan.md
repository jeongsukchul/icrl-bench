# General ICRL research plan

2026-12-13 · Pre-experiment design proposal · This document proposes training budgets and does not schedule any runs.

## 1. Research question

When tasks consistent with the same history require different decisions, does a policy that explicitly keeps several hypotheses adapt faster than a history-only policy with the same budget? How much of that gain comes from the distribution expressiveness of conditional Flow Matching (FM)?

A task `c` is drawn once per trial. In internal episodes only the physics state is reset and the history is kept. When the task changes, the history, caches and samples are all cleared. Weights are fixed during evaluation.

- The history `h_t` contains only the current observation and the previous actions, rewards, termination signals and last pre-reset observations. Rule IDs, maps, answers and future returns are excluded.
- The Teacher additionally receives the task information `c` on top of the same public observation. Only fixed task information goes into `z*=E(c)`. Object positions that change every time are separated from the task rules.
- The Student computes `u_t=H(h_t)`, `z_i~q(z|u_t)`. The default policy is `π(a|u_t,A({z_i}))`, where A is a permutation-invariant set encoder. A single sample, the sample mean and the whole set are compared separately.
- The main objective is `E[Σ_k Σ_t r_kt]`. General tasks have no cost, budget, dual or CTG. In the safety extension, the cumulative reward over K episodes and budget compliance in each episode are evaluated together.

If the sample noise is independent of the environment, `I(c;z_sample | h)=0`. A learned sample adds no new observational information to the history. Training efficiency, uncertainty representation, and the exploration effect of holding one hypothesis for some time are verified separately.

## 2. Comparisons required by prior work

| Work | What this design controls for |
|---|---|
| [Humplik et al., Meta reinforcement learning as task inference](https://arxiv.org/abs/1905.06424) | Belief learning with privileged answers already exists in prior work. Include a policy that learns from the same answers as an auxiliary loss and does not use samples. |
| [PEARL](https://proceedings.mlr.press/v97/rakelly19a.html) · [VariBAD](https://arxiv.org/abs/1910.08348) | Distinguish exploration that follows a single hypothesis from a policy conditioned on the whole distribution. Experiments that borrow modules are distinguished from reproductions of the originals. |
| [ASTEROID](https://arxiv.org/abs/2610.30105) | Include a baseline that imitates Teacher actions on history collected by the Student itself. History produced by the Teacher itself is a separate experiment. |
| [AMAGO](https://github.com/UT-Austin-RPL/amago) | An external ICRL baseline that supports discrete and continuous policies. The in-house Transformer PPO is not labeled AMAGO. |
| [FLORA](https://arxiv.org/abs/2601.07164) | Distinguish offline task inference based on invertible transforms from online conditional FM. Using a flow is not itself claimed as a new contribution. |
| [ICRL posterior sampling verification study](https://arxiv.org/abs/2610.28977) | Where possible, check whether predictions agree under the same sufficient statistics and whether the conditional mean of hypothesis probabilities is preserved before and after the next observation. The empirical scope of the original paper is bandits. |

## 3. Benchmarks and order

### A. Low-cost diagnostics

1. On the finite hypotheses of the [existing Experiment C](experiment_c.md), add a selector that draws the possible answer codes with exact probabilities and a selector that mixes in samples from other tasks. Uniformity is assumed only in this variant, where the exact posterior can be computed from the public candidates alone. Match the existing Teacher and the stochastic action random numbers. Distinguish diagnostics that replay records from actually re-running the policy.
2. In [Dark Key-to-Door](https://arxiv.org/pdf/2210.14215), enumerate key·door position pairs and remove the pairs that contradict the observation, reward and termination signals. Based on the original 9×9, H=50, first verify the implementation's start positions, overlaps, reward and reset rules. Normalize with the prior and likelihood, and do not use future information. On a small grid, check that full enumeration equals the one-step update.
3. Distinguish a policy that receives the true answer, a policy that draws once from the exact posterior, a policy that receives the whole posterior, and a policy that uses only the prior. A policy that uses exact samples is not guaranteed to be Bayes-optimal either.

### B. Candidates for the main general ICRL experiment

- Investigate [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid) first. The same rules are kept, and the initial object positions change every episode. Separate the public view from the internal goal/rules. Start by measuring whether different rules are possible for the same initial object configuration and whether the start observation alone determines the answer. Different rules with the same behavioral outcome are treated as equivalent.
- Separate measurements on the original task distribution from a control selected to have the same object list. A value that enumerates only rules while ignoring the partially observed state is not called the true posterior. If the likelihood of hidden state such as placement and view cannot be integrated, label it as an approximation.
- The long evaluation standard of [XLand-100B Appendix I](https://arxiv.org/pdf/2406.08973) is 1,024 unseen rules, K=500, 3 seeds. Distinguish it from short pilot experiments. Even under the same evaluation conditions, the raw scores of online RL and of training on offline data are not interpreted as the same data budget.
- [Symbolic Alchemy](https://github.com/google-deepmind/dm_alchemy/blob/master/dm_alchemy/ideal_observer/ideal_observer.py) is a separate verification candidate. Restrict to the settings that the official belief implementation supports, and cross-check against enumeration on small cases. If the per-environment rules are clear and a categorical is sufficient, do not claim that FM is necessary.
- [ICRL4AHT](https://github.com/AHT-Hub/ICRL4AHT) is a follow-up candidate in which the partner policy's role and continuous behavioral tendencies change together. Interact repeatedly with a fixed partner and evaluate partners unseen in training separately. The non-stationary problem of a changing partner is kept separate.
- Keep SafePoint·SafeCar of [SCARED](https://proceedings.mlr.press/v306/moeini26a.html) as the continuous-action safety extension. First verify a Teacher that is invariant to permuting the order of hazard zones. Use SafeVelocity only as a simple control when needed.

## 4. Decision criteria per stage

| Stage | Data to obtain | Next decision |
|---|---|---|
| 0. Task check | Short histories generated by the same policy, remaining hypothesis mass, how far the task can be identified from observations alone, differences in action and plan between hypotheses | If ambiguity exists only briefly at the start or the optimal actions of the candidates are the same, move that task to the controls. |
| 1. Decision check | With a common policy, compare exact samples, the prior, samples shuffled across tasks, and the answer. Also match the time for which the same hypothesis is held. | If exact samples do not help more than irrelevant samples, verify the set-conditioned policy. If both fail, inspect the decision maker and the Teacher first. |
| 2. Estimator comparison | With a common archive and frozen Teacher, compare the point estimate, diagonal·full Gaussian, GMM 2/4/8, a categorical where enumeration is possible, and FM. | If it is equal to the best GMM on the validation set, FM superiority is put on hold. Separate conditional-distribution recovery from policy effect. |
| 3. Online ICRL | Train the same Student backbone from scratch. Compare history-only, answer auxiliary loss only, the strongest non-FM estimator, and FM. | Check directly, with the difference in differences and its confidence interval, whether the FM gain is larger on tasks with high ambiguity. |
| 4. External comparison | Compare with AMAGO and ASTEROID, and later with SCARED in the safety extension. | Claim only the range in which the results repeat on new task families. Guidance and tilt are deferred as independent ablations. |

### Evaluation design

- Multimodality is not decided by the number of hypotheses or entropy alone. For discrete hypotheses, evaluate whether they require different observation outcomes and action plans. For continuous distributions, distinguish low-density regions between modes, resampling stability and predictive fit.
- Compute the weighted Jensen–Shannon divergence of the per-hypothesis Teacher action distributions consistent with the public history. When several actions are equally good, cross-check with the short-term return loss of executing the wrong hypothesis's action in the true task. Arbitrary choice differences of the Teacher can be the cause.
- Ambiguity levels are fixed before per-method evaluation, using a common exploration policy and independent diagnostic data. Difficulty bins are not redrawn from each policy's own history. Task difficulty, reward sparsity and Teacher success rate are reported together.
- On the same history, record the energy score against the Teacher's answer z and the next-interaction prediction error. Compute the energy gap and mode-probability error only when the exact posterior is known. Raw NLLs of discrete answers and continuous densities are not compared with each other.
- Separate step by step 1 sample versus a set of 16, and refresh intervals of 1 step, 8 steps and one episode. The control that shuffles posteriors swaps between independent trials within the same stage and observable task conditions. Match the latent input width of the candidate mean and the set encoder.
- First compare estimators on the common archive and re-evaluate with the actual policy. Then compare the condition where answers are re-collected on Student history. Make sure actual Teacher actions are not mixed into the history and do not expose the answer.

### Budget proposal and reporting

- The starting proposal for diagnostics is 256 tasks per distribution, K=20, history kept, evaluation seed 2026121303. K=20 is for internal comparison and is distinguished from the final protocol of each paper. For XLand, first fix the default horizon and version of the chosen environment.
- The starting proposal for main training is 30M valid transitions in total per method and seed, seeds 42/43/44. This includes Teacher training and separate archive collection. A shared Teacher or shared data is also counted in full in the independent-reproduction budget, and the actual reuse cost is recorded separately. If only labels are added to transitions the Student collected itself, the transitions are not counted twice. If the Teacher cannot solve the hard tasks, recompute the budget before proceeding with Student training.
- Within the same algorithm, match UTD, model size, number of tuning runs and number of samples. Across algorithms, report the transition count, the number of valid samples presented to training, extra labels, GPU time and inference latency separately. After a 3-seed screen, decide the number of additional independent seeds for the key comparisons according to the variance.
- Distinguish unseen ID tasks from OOD. Store per-episode and cumulative Return, success rate, time to first success and transition count. In safety tasks, also record the per-episode Cost, budget and violation rate and the cumulative cost, per-episode mean cost and cumulative episode violation rate. For general tasks without cost, mark these as not applicable. Pair identical tasks and random numbers, and keep per-training-seed results and task-level confidence intervals.

## 5. Scope of code changes

Reuse candidates are the heads and Euler integration of the [estimator](../src/icrl_bench/context/estimators/native_direct_z.py), the causal attention of the [sequence model](../src/icrl_bench/learners/scared/model.py), and the paired resampling of the [evaluation statistics](../src/icrl_bench/evaluation/controlled_stats.py). The existing task-specific frames and evaluation metrics are not brought along.

The [existing collector](../src/icrl_bench/pipelines/crax_posterior.py) includes budget and cost in the history, and the [existing policy](../src/icrl_bench/learners/ppo/native_posterior_ppo.py) uses a tanh Gaussian. Separate out a general history, a discrete categorical actor with a reward-only value, per-environment Teacher inputs, and independent diagnostic modules. The existing safety experiment settings are preserved as they are. The f1 environment checked so far has no xminigrid, dm_alchemy or amago packages, so dependencies must be verified separately in the follow-up implementation.
