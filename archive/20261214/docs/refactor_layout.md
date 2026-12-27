# ICRL Bench · code migration record

[DarkPoint comparison experiment settings and how to run it](paired_darkpoint.md)

The research code of the [earlier design proposal](refactor_layout_proposal.md) was migrated first. The development branch is `codex/safe-icrl-layout`. The package was moved to `icrl_bench`, and the old name is used only for compatibility imports. See the [current code review guide](icrl_code_review.md). Existing training keeps running from the frozen source at the original path. The old Git HEAD did not contain most of the current implementation, so after creating the worktree the source and configs of the current working directory were copied in. During review, running `git restore .` or `git add -A` in this tree can lose the copied implementation or mix in the deletions of the previous project.

## Research question and code boundaries

We infer a hidden task from the public interaction history and measure how this inference affects adaptation across episodes. For tasks with a budget, cost and violation rate are verified as well. The estimator and the action-selection rule must be changed independently to separate causes.

| Path (relative to `src/icrl_bench/`) | Role |
|---|---|
| `envs/xland.py`, `pipelines/xland.py` | XLand rules and history, public observation summary, per-task rollout |
| `envs/crax/`, `envs/scared.py` | DarkPoint, DarkAnt, Velocity, public SCARED scenarios, Goal environments |
| `envs/f1tenth/`, `env/`, `controllers/` | Continuous driving and DarkRacecar, vehicle physics, MPPI |
| `learners/scared/` | Models, replay training, joint training |
| `learners/ppo/`, `rl/` | ICRL PPO family, the existing F1 PPO-Lag and CRPO |
| `context/native_latent_teacher.py`, `rma/` | Privileged Teacher and F1 physics context |
| `context/estimators/` | Point estimate, Gaussian and FM that predict the z of the frozen Teacher, training statistics and diagnostics |
| `imitation/` | Demonstration learning, latent consistency, Point future-interaction prediction |
| `inference/evidence/` | Observed transitions, contact likelihood, feasible interval |
| `inference/readout.py` | Candidate mean, uniform sample, Teacher-cost-weighted sample |
| `pipelines/crax_tasks.py`, `crax_posterior.py`, `fm_collector.py` | Tasks and scenarios, public history and reset, PPO/SCARED collection and key distribution |
| `evaluation/` | Episode and prefix statistics, SafeVelocity paired evaluation |
| `samplers/`, `flow/`, `adaptation/` | Training DR and GMMVI, numerical integration, the existing F1 inference and AM |
| `deployment/`, the repository's `deploy/ros1/` | Policy bundle and real-vehicle deployment |

The old Python paths return the same module objects. Launch scripts live in `tools/`. The original Safe AD, the old PPO experiments, the DR configs and the deployment API are kept. Some training loops are still in run scripts. The BAM, CFG, shared pool and unified experiment generator of the old design proposal were not added at this stage.

## Experiment categories

| Comparison | Entry point | Interpretation |
|---|---|---|
| Teacher → archive → adapters | `tools/run_crax_multitask_posterior.py` | The point-estimate baseline that uses the same public evidence is `rma_event`. `rma` has no additional evidence. |
| 12M readout | `tools/run_crax_scared_latent_ablation.py` | Compares history, FM mean and FM sample at the same head width. The FM mean and the single sample use the same pretrained model. |
| 30M tilt | `tools/run_crax_fm_scared_tilt.py` | Compares vanilla with joint 1× and 2×. 30M is the total budget, and the Student target for joint is 27,000,600. |
| Safe AD | `tools/run_crax_safe_ad.py` | It uses separate demonstrations and a separate training objective, so the comparison includes the preparation cost. |

The DarkPoint settings of 12M and 30M are K=20, horizon=75, history kept across internal resets, evaluation seed 2026121001, and 32 tasks each for ID and OOD. `configs/studies/darkpoint/` is the list of the configs that existed at copy time and the hashes of the related frozen sources. The list alone does not tell whether a run is complete. Checkpoints and logs of runs in training stay in the original runs.

### Selection rules

- `standardized_readout` takes the mean or a uniform sample from the candidates obtained with 16 fixed symmetric noises and standardizes it with the archive statistics.
- `sample_world` returns the original z coordinate. The selection probability is $p_i=\operatorname{softmax}_i((V_C^T(o,z_i)-\max_j V_C^T(o,z_j))/\tau)$. At a positive temperature, hypotheses for which the Teacher expects a higher cost are drawn more often. This value does not directly measure the violation probability of the Student's actions.
- The observation likelihood, the Teacher's cost and the Student's actual episode violations are recorded separately. The current collector manages the sample-generation key, the selection key, the action key, the 8-step refresh and the hold. The actual interval and particle count are per-experiment arguments.
- The two comparisons differ in normalization, noise, training scheme and budget. The two tables cannot be combined to compute the causal effect of tilt.

### Next verification order

1. Compare history, point, Gaussian and FM with the same Teacher, archive, public evidence, policy width, training seed and total cost. Not every combination of the already implemented heads and SCARED has been run.
2. For FM, compare the mean, a uniform sample, a Gaussian with the same mean and variance, and cost tilt. Match the number of candidates, the refresh interval, the normalization and the noise. Separate the effect of the distribution representation from that of plain action variation.
3. Split the segments where observations alone allow several placements from the segments where additional clues appeared, and check on the same evaluation tasks whether keeping the risky hypothesis is connected to an actual reduction in violations.
4. Report, per ID/OOD, the Return, Cost and budget violation rate at each k together with the cumulative Return, Cost, mean Cost and cumulative episode violation rate. Show the fraction of tasks with at least one violation separately.

## Local verification

Do not change the editable install of the shared Python environment. When CRAX is needed, set CRAX_ROOT to the parent of the external CRAX source. RUNS is the absolute path of the runs of the original repository.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
python tools/verify_study_snapshot.py --runs "$RUNS" configs/studies/darkpoint/*.json
JAX_PLATFORMS=cpu python -m pytest -q tests/test_posterior_layout.py tests/test_crax_multitask_posterior.py tests/test_standalone.py
python tools/run_crax_fm_scared_tilt.py --help
python tools/check_darkpoint_rollout.py --before "$RUNS/.." \
  --source "$RUNS/CRAX_DARKPOINT_SCARED_FM_SCRATCH_20261212/preparation"
```

Runs that need the configs and weights of past experiments must be given those input paths separately. The verified external CRAX path is `$RUNS/CRAX_MULTITASK_20M_20261208/code/vendor`.
