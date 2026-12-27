# DarkPoint pipeline review

The first review takes `fm_sample` and `fm_tilt` of the general variant as a pair. Next, in the experiment that controls the number of goal candidates, `fm` and `tilt` of `M2` are compared. The two comparisons differ in policy training method and observed information, so each is interpreted on its own.

| What to check | DarkPoint | DarkPoint-Multimodal |
|---|---|---|
| Question | Under the same SCARED condition, does changing the posterior or readout change adaptation? | With 1, 2 or 4 possible goals, how does the estimator change the decisions of a fixed policy? |
| Actual hidden information | Goal and hazard-zone layout | The true goal among public candidates. Hazard zones are fixed |
| What is trained | The prepared Teacher and estimator are fixed; the Student policy and critic are trained | The Teacher and execution policy are fixed; the estimator head is trained |
| Unit of repetition | `seed_role=training` | `seed_role=estimator`. Fixed controls are `fixed`; rows whose raw data are aggregated are `aggregate` |
| W&B filter | `task=DarkPoint`, `job=scared` | `task=DarkPoint-Multimodal`, `job=evaluation`, for example `modes=2` |
| Experiment list | General | Multimodal |

## Where to look first when modifying

| Scope of change | Functions to find in the implementation | Regression test |
|---|---|---|
| Posterior training | [fit_adapter](../tools/run_crax_multitask_posterior.py) → [adapter_update](../src/icrl_bench/context/estimators/posterior.py) | [Input history and candidate generation](../tests/test_native_direct_z.py) |
| Sample selection | [make_sampler](../src/icrl_bench/pipelines/fm_collector.py) → [read_candidates](../src/icrl_bench/inference/readout.py) | [Shared noise, clipping, standardization](../tests/test_paired_darkpoint.py) |
| Student training | [run_student](../tools/run_paired_darkpoint.py) → [train, replay_rows](../tools/run_crax_fm_scared_tilt.py) | [Previous action and next code](../tests/test_crax_multitask_posterior.py), [SCARED update](../tests/test_scared_execution.py) |
| Public goal hypotheses | [train, propose, update_mask](../src/icrl_bench/pipelines/controlled.py) | [Causality and candidate mask](../tests/test_experiment_c.py) |
| Evaluation and groups | [report](../src/icrl_bench/pipelines/darkpoint_study.py), [run_labels](../src/icrl_bench/tracking/labels.py) | [Comparison conditions](../tests/test_matched_latent.py), [Log axes and groups](../tests/test_offline.py) |

## 1. Following one transition in the general variant

First find the two calls `collector` and `scared.train` in `run_student` of the [run script](../tools/run_paired_darkpoint.py). In [train](../tools/run_crax_fm_scared_tilt.py), check the order of collection, training, evaluation and saving within one round. Restart on this path uses `progress.json` and checkpoint hashes. [replay.py](../src/icrl_bench/learners/scared/replay.py) is used by a separate CRAX preparation path.

| Step | Python entry point | Values to check directly |
|---|---|---|
| 1 | [run_paired_darkpoint.main](../tools/run_paired_darkpoint.py) → [validate, preparation](../src/icrl_bench/pipelines/darkpoint_study.py) | The arm, seed, UTD and transition budget in [paired.yaml](../configs/studies/darkpoint/paired.yaml) and the Teacher/archive/FM hashes. The config.json of the run folder takes precedence. |
| 2 | [run_student](../tools/run_paired_darkpoint.py) | The four branches `explicit`, `use_set`, `active`, `cost_fn`. Check that the same FM checkpoint is used. |
| 3 | [Protocol.frame, evidence_update](../src/icrl_bench/pipelines/crax_posterior.py) → [make_collector](../src/icrl_bench/pipelines/fm_collector.py) | The order of the current public state, the previous transition and the accumulated evidence. The estimator receives the history representation and the evidence. Check that the hidden layout does not leak into the input before action selection. |
| 4 | [make_posterior, make_sampler](../src/icrl_bench/pipelines/fm_collector.py) → [read_candidates, sample_world](../src/icrl_bench/inference/readout.py) | `[B,N,D]` candidates → selection → standardization. Sample draws a uniform index, Mean takes the latent mean, and Tilt draws weighted by Teacher cost. |
| 5 | [the explicit_actor branch of make_collector](../src/icrl_bench/pipelines/fm_collector.py) → [replay_batch, _encode, td_targets, learner_step](../src/icrl_bench/learners/scared/learner.py) | Check that the collected code is stored in replay unchanged. Reward TD cuts the bootstrap at `terminal`, Cost TD at `reset`. Also check `episode_excess` and the dual update. |
| 6 | [curve, matched_signature, report](../src/icrl_bench/pipelines/darkpoint_study.py) | Check the evaluation seed, task hash, K, horizon, whether history is kept, the number of Student transitions and `by_trial`. Run report after all arms have finished. |

### Policy input and candidate selection

- `policy_input=history` means history and a zero vector, `history+z` history and the selected code, `public+z` the current public state and the code, and `public+set` the public state and the candidate set. Even with `public+z`, the posterior can use history.
- FM Tilt in `darkpoint_progress_20261214` is `history+z`. [strict](../configs/studies/darkpoint/strict.yaml) and [matched](../configs/studies/darkpoint/matched.yaml) differ in policy input. `darkpoint_mixture` uses GMM in the general variant.
- The paired defaults are 8 pairs of symmetric Gaussian noise, 16 candidates and 16 FM Euler steps. The code is refreshed when step is a multiple of 8 and held in between. Even two experiments with the same seed have different subsequent histories once their actions diverge.
- The Tilt logit is `(V_cost(public, z_i) - max_j V_cost(public, z_j)) / temperature`. The second output of [values_from_code](../src/icrl_bench/context/native_latent_teacher.py) has no action input. It weights high Teacher expected cost and does not directly minimize the violation probability of the Student's actions.
- The total transitions including preparation cost are Teacher 1,999,975 + archive 999,425 + Student 27,000,600 = 30,000,000. `history_full` is the control that puts everything into the Student. Re-check the actual values in each config.

## 2. Following one candidate in the multimodal experiment

1. In [run_multimodality.main](../tools/run_multimodality.py), check the order `fit → diagnose → rollout → report` and the Teacher hash. [Experiment C](../configs/studies/darkpoint/multimodality.yaml) and [decision](../configs/studies/darkpoint/decision.yaml) differ in task count and seeds.
2. In [controlled.train, condition, propose](../src/icrl_bench/pipelines/controlled.py), the 18-dimensional input of the goal and hazard zones for each candidate is encoded by the Teacher. The estimator takes 2 coordinates and 4 survival-mask bits as input. Point uses MSE, Gaussian NLL, and FM velocity MSE.
3. In [update_mask, sensed_step, make_run](../src/icrl_bench/pipelines/controlled.py), check that only candidates contradicted by the observed success flag are removed. `M1/M2/M4` is the initial number of goal candidates. Distinguish it from the FM sample count. The true correct code must not enter the input of any estimator other than the Oracle.
4. In [recheck_darkpoint](../tools/recheck_darkpoint.py) → [report_darkpoint_decision.report](../tools/report_darkpoint_decision.py), coordinates, order, budget, random numbers and Oracle results are cross-checked. The general evaluation folder of `darkpoint_decision` failed the task-pairing verification, so only `matched/curves.csv` is collected. The early Experiment C and its controls are kept as a separate study.

## 3. Inspecting evaluation and logs directly

Run from the repository root. The following checks need no GPU, W&B login or training run. On this server, use Python 3.10 of the verified f1 environment. With the default Python 3.13, the process was observed to exit while loading the JAX plugin.

```bash
cd ~/sukchul/icrl-bench
export PATH="$HOME/miniconda3/envs/f1/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/tools:$PWD/build/deps"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
python --version
python tools/import_wandb_local.py --check
python tools/check_darkpoint_tracking.py
python -m pytest -q -p no:cacheprovider tests/test_offline.py tests/test_icrl_contract.py \
  tests/test_paired_darkpoint.py tests/test_darkpoint_explicit.py tests/test_matched_latent.py
```

[check_darkpoint_tracking.py](../tools/check_darkpoint_tracking.py) recomputes the tags and groups of the current index. For the general variant it checks task hashes and metrics in the evaluation JSON of the recorded checkpoints, and for the multimodal one it recomputes per-episode numbers from trials.csv. Because this check reads existing results, it does not prove the code version at actual training time or the reproducibility of the environment.

| Comparison item | Verdict criterion |
|---|---|
| Training amount | For `eval_ID` and `eval_OOD`, match `axis/total_interactions` including preparation cost. `ID` and `OOD` are each Run's final evaluation, so first check that `ID_checkpoint` and `OOD_checkpoint` are the same. |
| Adaptation | Look at per-task Return, Cost and violation rate for k=1…K together with cumulative Return, cumulative Cost, cumulative mean Cost and cumulative episode violation rate. Keep ID and OOD separate. |
| Safety | The original budget is applied every episode. A violation is `cost > budget`. The fraction of tasks with at least one violation is distinct from the cumulative episode violation rate. |
| Success | In binary-Return tasks, safe success is `(return > 0) & (cost <= budget)`. Both conditions are checked on the same task and episode. It cannot be recovered from the mean success rate and violation rate alone. Also look at the number of failures before the first success, the re-success rate after a success, and the safe success rate of the last 5 episodes. |

## 4. Reflecting a new Run in W&B

The order is [records.collect](../src/icrl_bench/tracking/records.py) → [run_labels](../src/icrl_bench/tracking/labels.py) → [offline.write_wandb](../src/icrl_bench/tracking/offline.py) → [import_wandb_local](../tools/import_wandb_local.py).

- A new general-variant run uses `runs/darkpoint_<study>/seed_<seed>/<arm>/config.json` and `evaluation/<step>.json`. Multimodal keeps cfg, fit artifacts, curves.csv and trials.csv under `runs/darkpoint_multimodal_<study>/`. The standard collector also recognizes the older names and config formats.
- The group key is the task, study, method, seed role and the recorded comparison settings. Training or estimator repetition seeds, GPU and progress stage are excluded. Settings such as evaluation seed, noise seed, readout, temperature and candidate count are distinguished. When a new hyperparameter appears, fix the comparison fields in records.py and the group-separation test in tests/test_offline.py together.
- To refresh offline only, run `python -m icrl_bench.tracking.offline`. For DarkPoint, the [live and auxiliary collection services](live_wandb.md) reflect results in local W&B automatically. To reflect the full snapshot manually, run the command below. After the first login, the saved local key is reused.

```bash
~/.local/share/icrl-wandb-server/import-runs --refresh
```

In the official UI, open `icrl-bench → Runs` and select the tag `snapshot=current` and the desired task and job. Group with **Group → Group**. Past records of an updated same seed are preserved in a separate group with `snapshot=previous`. For an existing server Run only the name, group, job and tags are updated, so the old config.task may remain. Use **Tags** for filtering.
