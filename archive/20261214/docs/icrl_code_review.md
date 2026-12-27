# ICRL Python review guide

[Python call order, W&B groups and raw-data verification for the DarkPoint general and multimodal variants](darkpoint_pipeline_review.md)

## Identify the code that runs first

1. Check the working directory, Python executable, PYTHONPATH, config file, arm and seed of the training command. Even at the same Git HEAD, the uncommitted files of a worktree and of per-experiment snapshots can differ.
2. Record the `__file__` of the modules actually imported and the SHA-256 of the training artifacts. Distinguish the training code that is running, the archived results and the code under development.
3. New implementations go under `icrl_bench`. The old `safe_racing` name is for compatibility. Do not modify existing checkpoints, old file names in configs, or external run snapshots.

## Python call paths

|Section under review|XLand · general ICRL|DarkPoint · budget-constrained ICRL|
|---|---|---|
|Task definition|[RuleSet loading](../src/icrl_bench/envs/xland.py)|[Environments and scenarios](../src/icrl_bench/envs/crax/scenarios.py)|
|Collection and history|[current, summary, runner](../src/icrl_bench/pipelines/xland.py)|[Protocol.frame, feedback, evidence_update](../src/icrl_bench/pipelines/crax_posterior.py)|
|Representation learning|[History, Head, draw](../src/icrl_bench/imitation/xland_posterior.py)|[Teacher](../src/icrl_bench/context/native_latent_teacher.py), [adapter_update](../src/icrl_bench/context/estimators/posterior.py)|
|Candidate handling|[code, readout, objective](../src/icrl_bench/learners/ppo/xland_joint.py)|[make_sampler](../src/icrl_bench/pipelines/paired_readout.py), [make_collector](../src/icrl_bench/pipelines/fm_collector.py)|
|Training entry point|[train_xland_joint.py](../tools/train_xland_joint.py)|[run_paired_darkpoint.py](../tools/run_paired_darkpoint.py) → [run](../tools/run_crax_scared_latent_ablation.py) → [train](../tools/run_crax_fm_scared_tilt.py)|
|Update|[PPO](../src/icrl_bench/learners/ppo/xland.py)|[replay_batch, _encode, td_targets, episode_excess, learner_step](../src/icrl_bench/learners/scared/learner.py)|
|Evaluation|[report_xland_posterior.py](../tools/report_xland_posterior.py)|[paired_darkpoint.py](../src/icrl_bench/evaluation/paired_darkpoint.py)|

## Items to check for every change

- **History**. At time t, the current public observation and the transitions complete up to just before are used. Check that the current Student output stays the same when future rewards, costs, padding and the hidden goal are changed. Keep internal episode resets separate from task termination.
- **Input path**. Cross-check the actual inputs in actor, critic, target and replay. The input of the DarkPoint explicit path is the 26 public state values and the selected z. The history path is the 64-dimensional history representation plus the additional code. In XLand the public view and goal information enter separately. Hidden rules are used only for supervision.
- **Distribution and selection**. Trace Teacher encoding, train-split normalization, noise, integration, restoration and candidate selection one by one. Distinguish the latent mean, a uniform draw and the action-distribution mean over the same candidates. Check the candidate axis and the time axis.
- **Optimization**. State the frozen parameters and the parameters actually included in the optimizer. Joint PPO must recompute the log probability under the conditions used at collection. For SCARED, check reset in the cost TD and terminal in the reward TD, the cost-excess aggregation and the dual sign.
- **Evaluation**. Check the seed, ID/OOD, task IDs, K, H, history retention and valid transition count. Use the same evaluation tasks for every method. Separate per-episode values from cumulative values, and set cost and violation to NA when there is no budget. The budget is applied independently every episode.
- **Regression**. For structural changes, compare with the previous output under the same inputs, random numbers and parameters. For algorithm changes, write in the test which outputs should change and why.

## Review result format

Record in this order: changed files and functions → formulas or input·output shapes → the boundary between public information and training signals → tests checked and differences → remaining risks → whether retraining is needed. For comparison results, distinguish full-training checks from unit tests and short rollout checks.
