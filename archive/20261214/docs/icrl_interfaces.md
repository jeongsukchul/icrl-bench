# ICRL common interface

The Python types shared by DarkPoint and XLand are [TrialSpec](../src/icrl_bench/tasks.py), [LatentSpec](../src/icrl_bench/inference/spec.py) and [RunRecord](../src/icrl_bench/tracking/records.py). Evaluation uses [adaptation_curve](../src/icrl_bench/evaluation/episode_metrics.py). The model function names below are **design notation** for comparing the two implementations. The actual calls can be found through each link and the [review guide](icrl_code_review.md).

## Changing the posterior and readout under the same policy training condition

The candidate generator returns `[B,N,D]`. The common function [read_candidates](../src/icrl_bench/inference/readout.py) takes the same candidates and returns `(selected code, ESS)`. `sample` draws one uniformly for each task. `mean` averages over the candidate axis. With N=16, both conditions generate 16. The policies of the two conditions can act differently, so the training trajectories themselves are not guaranteed to be the same.

```python
from icrl_bench.inference.spec import LatentSpec
from icrl_bench.inference.readout import read_candidates

spec = LatentSpec("fm", "mean", particles=16)
z, ess = read_candidates(candidates, spec, selection_key)
```

|Aspect|DarkPoint|XLand|
|---|---|---|
|Policy training|SCARED, frozen estimator|PPO, joint training of the history encoder and posterior|
|Experiment conditions|Gaussian, GMM, FM × sample, mean|Gaussian, FM × sample, mean|
|Policy input|public state + z₃₂|public view·goal + z₆₄|
|Candidate generation|16 symmetric noises, 16 FM Euler steps|16 generated from a per-task key, 32 FM Euler steps|
|Aggregation coordinates|Selection after restoring Teacher coordinates and clipping, standardization for the policy|Selection after per-candidate tanh|
|Refresh|Episode start and every 8 steps|Start of each 81-step segment|

Compare within each column. The conditions above do not include learnable set aggregation, a history bypass connection or cost tilt. The existing XLand `fm_mix16` is a separate condition that averages **action probabilities at evaluation time** in a model trained with a single sample. The XLand GMM also reuses the log probability of the component drawn by PPO, so it was kept on the existing single-sample path.

### DarkPoint

`matched: true` in [matched.yaml](../configs/studies/darkpoint/matched.yaml) fixes a policy that receives only one explicit code. [make_posterior](../src/icrl_bench/pipelines/paired_readout.py) builds the candidates, and make_sampler converts the selection result to the replay format. Preparation follows the [paired guide](paired_darkpoint.md). The commands below are a step-by-step example. Prepare the frozen Teacher, archive and FM in SOURCE and use the same config for every step.

```bash
cfg=configs/studies/darkpoint/matched.yaml
out=runs/darkpoint_matched
python tools/run_paired_darkpoint.py plan --config "$cfg" --source "$SOURCE" --output "$out"
python tools/run_paired_darkpoint.py prepare --config "$cfg" --source "$SOURCE" --output "$out"
python tools/run_paired_darkpoint.py train --config "$cfg" --source "$SOURCE" --output "$out" --arm gaussian_mean --seed 42
# Run after all three seeds of the six conditions are complete
python tools/run_paired_darkpoint.py report --output "$out"
```

In the final report, cross-check the checkpoint hash of the shared posterior and the training settings and evaluation scenarios of all arms.

### XLand

`gaussian_sample16`, `gaussian_mean16`, `fm_sample16` and `fm_mean16`, registered in [XLAND_MATCHED](../src/icrl_bench/inference/spec.py), are used under the same names in training and evaluation. The [training code](../src/icrl_bench/learners/ppo/xland_joint.py) applies the same generation and selection procedure to collection, bootstrap and the PPO update. Per-sample keys are stored, so even when minibatches are reshuffled the same z is recovered under the same parameters. The CLI `--posterior` is the weight of the supervised loss. The model type is selected with `--arm`.

```bash
python tools/train_xland_joint.py --arm fm_mean16 --seed 42
python tools/eval_xland_joint.py --arm fm_mean16 --seed 42
# Run after all three seeds of the four conditions are complete
python tools/report_xland_joint.py --matched
```

Results are written to `runs/xland_joint/matched/`. Check intermediate experiments by updating the [local dashboard](offline.md). The commands above are not added to the default automatic queue.

## 1. Tasks and observations

Within one trial, the same single hidden task is kept for up to K episodes. B is the number of parallel tasks, L the history length, N the number of candidates and D the latent dimension.

|Item|DarkPoint|XLand|
|---|---|---|
|TrialSpec|K=20, H=75, with budget|K=20, H=243, no budget|
|Public information|Physics observation, remaining budget, initial budget, time|View and public goal|
|Private supervision information|1 goal and 8 hazard positions|Hidden rules|
|History|[Protocol.frame and feedback](../src/icrl_bench/pipelines/crax_posterior.py)|[Per-segment tokens and mask](../src/icrl_bench/pipelines/xland.py)|

At action time t, only the current public observation and the transitions complete up to t−1 are allowed. DarkPoint passes the previous reward, cost, termination flag, position and action. At the end of an internal episode, the state and budget are reset and the history is preserved. When the trial ends, the history is cleared too. The XLand reset control clears the history at the start of every episode.

## 2. Model boundaries

Below is pseudocode showing the shapes and the flow of information. Parameters and JAX state are omitted.

```python
target_z = teacher.encode(private)             # [B,D], for supervision
memory = history.encode(public_tokens, valid)  # [B,F] or [B,L,F] with mask
loss = posterior.loss(memory, target_z, key)   # only in conditions that use supervision
codes = posterior.draw(memory, key, N)         # [B,N,D]
z = readout(codes, public, selection_key)      # usually [B,D]
action = policy(public, z, action_key)
```

- When the Teacher is frozen, no gradient is sent from target_z to the Teacher. private is not passed to Student inference.
- The point estimate outputs one vector. Gaussian draws samples from a mean and variance, and FM starts from noise and integrates a conditional velocity. To add an FM that attends to tokens directly, keep tokens and valid in memory and match the candidate output shape.
- The [actual DarkPoint selector](../src/icrl_bench/pipelines/paired_readout.py) combines a candidate generator with the common readout. In the matched setting, N=16, D=32 and 16 FM Euler steps. sample draws one candidate uniformly and mean averages only over the candidate axis. tilt computes softmax(V / T) from public information and the Teacher cost V of each candidate and draws one. set passes all candidates flattened and aggregates them in a [separate module](../src/icrl_bench/learners/scared/belief.py).
- The [DarkPoint collector](../src/icrl_bench/pipelines/fm_collector.py) holds the selected code for up to 8 steps depending on the config. The explicit condition uses the 26-dimensional public input and the 32-dimensional z. The history+z condition uses the 64-dimensional history representation and the 32-dimensional z. The posterior type and whether the policy can access history are separate experimental variables.
- The code of [XLand joint](../src/icrl_bench/learners/ppo/xland_joint.py) takes the representation of the relevant segment from the history tokens [B,60,540]. The code width in the general condition is 64. skip concatenates h and z. fm_mix16 [averages action probabilities at evaluation time](../tools/eval_xland_joint.py). Distinguish it from the latent mean.

## 3. Collection and training

|What changes|Functions to review|Invariants|
|---|---|---|
|DarkPoint SCARED|[replay, _encode, td_targets](../src/icrl_bench/learners/scared/learner.py)|The public inputs and codes of collection and replay match. The reward bootstrap is cut at terminal and the cost bootstrap at reset.|
|XLand joint PPO|[code, readout, objective](../src/icrl_bench/learners/ppo/xland_joint.py)|The key and GMM component used at collection are reused. Padding is excluded from the loss. The posterior and interaction predictor loss weights are recorded.|

## 4. Evaluation and records

Split by training seed and ID/OOD, and pass returns[B,K] and optionally costs[B,K] and budgets[B]. cost > budget is decided every episode. The episode violation rate up to k differs from the fraction of tasks with at least one violation up to k.

```python
from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.tracking.records import record, episodes

curve = adaptation_curve([[0, 1], [1, 0]])
run = record("demo", "fm", 42, "runs/demo/fm/42", {})
run["config"].update(K=2, H=75, eval_seed=7, history_retained=True)
episodes(run, "ID", [[0, 1], [1, 0]], costs=[[1, 2], [2, 0]], budgets=[1, 1])
```

A RunRecord has study, method, seed, source, config, axes and series. axes["ID"] is episode, and each row of series["ID"] is x=k and several metrics. Training and checkpoint evaluation are recorded as separate groups. For a new task, connect to [collect](../src/icrl_bench/tracking/records.py) a function that reads its results into RunRecords. Reading results does not load environments or checkpoints. [Offline usage](offline.md)
