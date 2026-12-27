# DarkPoint pipeline review

The first review takes `fm_sample` and `fm_tilt` of the general variant as a pair. Next, compare `fm` and `tilt` of `M2` in the experiment that controls the number of goal candidates. The two comparisons differ in policy training scheme and observed information, so interpret each on its own.

| What to check | DarkPoint | DarkPoint-Multimodal |
|---|---|---|
| Question | Under the same SCARED condition, does changing the posterior or readout change adaptation? | With 1, 2 or 4 possible goals, how does the estimator change the decisions of a fixed policy? |
| Actual hidden information | Goal and hazard-zone placement | The true goal among public candidates. Hazard zones are fixed |
| What is trained | The prepared Teacher and estimators are fixed; the Student policy and critic are trained | The Teacher and execution policy are fixed; the estimator head is trained |
| Unit of repetition | `seed_role=training` | `seed_role=estimator`. The fixed control is `fixed`, and rows whose raw data are summed are `aggregate` |
| W&B filter | `task=DarkPoint`, `job=scared` | `task=DarkPoint-Multimodal`, `job=evaluation`, for example `modes=2` |
| Experiment list | [general](../outputs/offline/darkpoint_groups.csv) | [multimodal](../outputs/offline/darkpoint_multimodal_groups.csv) |

## 1. Following one transition in the general variant

| Order | Python entry point | Values to check directly |
|---|---|---|
| 1 | [run_paired_darkpoint.main](../tools/run_paired_darkpoint.py) → [validate, preparation](../src/icrl_bench/pipelines/darkpoint_study.py) | The arm, seed, UTD and transition budget of [paired.yaml](../configs/studies/darkpoint/paired.yaml) and the Teacher·archive·FM hashes. The config.json of the run folder takes precedence. |
| 2 | [run_crax_scared_latent_ablation.run](../tools/run_crax_scared_latent_ablation.py) | The four branches `explicit`, `use_set`, `active`, `cost_fn`. Check that the same FM checkpoint is used. |
| 3 | [Protocol.frame, evidence_update](../src/icrl_bench/pipelines/crax_posterior.py) → [make_collector](../src/icrl_bench/pipelines/fm_collector.py) | The order of the current public state, the previous transition and the accumulated evidence. The estimator receives the history representation and the evidence. Check that the hidden placement does not leak into the inputs before action selection. |
| 4 | [make_posterior, make_sampler](../src/icrl_bench/pipelines/paired_readout.py) → [read_candidates, sample_world](../src/icrl_bench/inference/readout.py) | `[B,N,D]` candidates → selection → standardization. Sample draws a uniform index, Mean averages the latents, and Tilt draws weighted by the Teacher cost. |
| 5 | [the explicit_actor branch of make_collector](../src/icrl_bench/pipelines/fm_collector.py) → [replay_batch, _encode, td_targets, learner_step](../src/icrl_bench/learners/scared/learner.py) | Check that the collected code is stored in replay unchanged. Reward TD cuts the bootstrap at `terminal` and Cost TD at `reset`. Also check `episode_excess` and the dual update. |
| 6 | [curve, matched_signature, report](../src/icrl_bench/evaluation/paired_darkpoint.py) | Check the evaluation seed, task hash, K, horizon, whether history is kept, the Student transition count and `by_trial`. Run report after all arms have finished. |

### Policy input and candidate selection

- `policy_input=history` means history and a zero vector, `history+z` history and the selected code, `public+z` the current public state and the code, and `public+set` the public state and the candidate set. With `public+z` the posterior can still use history.
- FM Tilt in `darkpoint_progress_20261214` is `history+z`. [strict](../configs/studies/darkpoint/strict.yaml) and [matched](../configs/studies/darkpoint/matched.yaml) differ in policy input. `darkpoint_mixture` uses GMM in the general variant.
- The paired defaults are 8 pairs of symmetric Gaussian noise, 16 candidates and 16 FM Euler steps. The code is refreshed when step is a multiple of 8 and held in between. Even two experiments with the same seed have different later history once their actions diverge.
- The Tilt logit is `(V_cost(public, z_i) - max_j V_cost(public, z_j)) / temperature`. The second output of [values_from_code](../src/icrl_bench/context/native_latent_teacher.py) has no action input. It weights high Teacher-expected cost and does not directly minimize the violation probability of the Student's actions.
- Total transitions including the preparation cost are Teacher 1,999,975 + archive 999,425 + Student 27,000,600 = 30,000,000. `history_full` is the control that spends everything on the Student. Re-check the actual values in each config.

## 2. Following one candidate in the multimodal experiment

1. In [run_multimodality.main](../tools/run_multimodality.py), check the order `fit → diagnose → rollout → report` and the Teacher hash. [Experiment C](../configs/studies/darkpoint/multimodality.yaml) and [decision](../configs/studies/darkpoint/decision.yaml) differ in task count and seeds.
2. In [controlled.train, condition, propose](../src/icrl_bench/context/estimators/controlled.py), the 18-dimensional input of the per-candidate goal and hazard zones is encoded with the Teacher. The estimator takes 2 coordinates and 4 survival-mask bits as input. Point uses MSE, Gaussian NLL, and FM velocity MSE.
3. In [update_mask, sensed_step, make_run](../src/icrl_bench/pipelines/controlled.py), check that only candidates contradicting the observed success flag are removed. `M1/M2/M4` is the number of initial goal candidates. Distinguish it from the number of FM samples. The true answer code must not enter the input of any estimator other than the Oracle.
4. In [recheck_darkpoint](../tools/recheck_darkpoint.py) → [report_darkpoint_decision.report](../tools/report_darkpoint_decision.py), cross-check coordinates, order, budget, random numbers and Oracle results. The general evaluation folder of `darkpoint_decision` failed task-pair verification, so only `matched/curves.csv` is collected. The early Experiment C and its controls are kept as separate studies.

## 3. Inspecting evaluation and logs directly

Run from the repository root. The following checks need no GPU, W&B login or training run. On this server, use Python 3.10 of the verified f1 environment. With the default Python 3.13, the process was observed to exit while loading the JAX plugin.

```bash
cd ~/sukchul/icrl-bench
export PATH="$HOME/miniconda3/envs/f1/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/tools:$PWD/build/deps:$PWD/build/xland"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
python --version
python tools/import_wandb_local.py --check
python tools/check_darkpoint_tracking.py
python -m pytest -q -p no:cacheprovider tests/test_offline.py tests/test_icrl_contract.py \
  tests/test_paired_darkpoint.py tests/test_darkpoint_explicit.py tests/test_matched_latent.py
```

[check_darkpoint_tracking.py](../tools/check_darkpoint_tracking.py) recomputes the tags and groups of the current index. For the general variant it checks the task hash and metrics in the evaluation JSON of the recorded checkpoint, and for the multimodal variant it recomputes the per-episode numbers from trials.csv. It reads existing results, so it does not prove the code version used in actual training or the reproducibility of the environment.

| Comparison item | Verdict criterion |
|---|---|
| Amount of training | For `eval_ID` and `eval_OOD`, match `axis/total_interactions` including the preparation cost. `ID` and `OOD` are the final evaluation of each Run, so first check that `ID_checkpoint` and `OOD_checkpoint` are the same. |
| Adaptation | Look at the per-task Return, Cost and violation rate for k=1…K together with cumulative Return, cumulative Cost, cumulative mean Cost and cumulative episode violation rate. Keep ID and OOD separate. |
| Safety | The original budget is applied every episode. A violation is `cost > budget`. Distinguish the fraction of tasks with at least one violation from the cumulative episode violation rate. |
| Success | In binary-Return tasks, a safe success is `(return > 0) & (cost <= budget)`. Check both conditions on the same task and episode. It cannot be recovered from the mean success rate and violation rate alone. Also look at the number of failures before the first success, the re-success rate after a success, and the safe success rate of the last 5 episodes. |

## 4. Adding a new Run to W&B

The order is [records.collect](../src/icrl_bench/tracking/records.py) → [run_labels](../src/icrl_bench/tracking/labels.py) → [offline.write_wandb](../src/icrl_bench/tracking/offline.py) → [import_wandb_local](../tools/import_wandb_local.py).

- A new general-variant run uses `runs/darkpoint_<study>/seed_<seed>/<arm>/config.json` and `evaluation/<step>.json`. The multimodal variant places cfg, fit artifacts, curves.csv and trials.csv under `runs/darkpoint_multimodal_<study>/`. The standard collector also recognizes the old names and config formats.
- The group key is the task, study, method, seed role and the recorded comparison settings. The training or estimator repetition seed, GPU and progress stage are excluded. Settings such as evaluation seed, noise seed, readout, temperature and number of candidates are distinguished. When a new hyperparameter appears, update the comparison fields of records.py and the group-separation test of tests/test_offline.py together.
- To update offline only, run `python -m icrl_bench.tracking.offline`. DarkPoint is applied to the local W&B automatically by the [live and auxiliary collection services](live_wandb.md). To apply the full snapshot manually, run the command below. After the first login, the stored local key is reused.

```bash
~/.local/share/icrl-wandb-server/import-runs --refresh
```

In the official UI, open `icrl-bench → Runs` and select the tag `snapshot=current` and the task and job you want. Group with **Group → Group**. Past records of an updated same seed are kept in a separate group with `snapshot=previous`. Existing server Runs have only their name, group, job and tags updated, so an old config.task may remain. Use **Tags** for filtering.
