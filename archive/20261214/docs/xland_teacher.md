# XLand-MiniGrid · Diagnosis of a Teacher given the goal and rules

## Purpose and scope

Check whether a policy that knows the actual transformation rules obtains higher reward given the same 5×5 local observation and goal. At this stage, no Student that infers from history and no FM is trained.

xminigrid 0.9.3, XLand-MiniGrid-R1-9x9, H=243. From small-1m of the [official environment](https://github.com/dunnolab/xland-minigrid), only types 1, 3 and 11–14, where a single object is the goal, are used. The original environment reward and the 6 actions are used as they are. Safety cost and budget are undefined, so Cost and violation rate are not applicable (NA).

- The 65,536 training, 256 validation and 256 ID tasks have 1~2 rules. The 256 OOD tasks have 3 rules. OOD also includes differences in rule combinations and difficulty. The separate validation set was not used to select the final model.
- The 240 rows of the 120 same-goal·initial-object pairs found in the [earlier diagnosis](icrl_pilot.md) were excluded from all four splits above. Within a pair, the initial object order is unified so that they are compared on the same placement. Row IDs and the specifications combining goal and rules do not overlap between splits either.
- Split seed 2026121305, training seeds 42, 43, 44, evaluation seed 2026121306. Each task is reset independently 20 times, and the same random numbers are shared across models and training seeds. Actions are stochastic at evaluation, with no weight updates and no history retention. The sum over K=20 is repeated performance and is not interpreted as adaptation.
- Training uses 30,146,560 new transitions per model, 1,024 environments, rollout 32, 920 collections, 4 PPO epochs, minibatch 2,048, and 58,880 optimizer updates in total. GAE λ=0.95, γ=0.99, PPO clip 0.2, entropy coefficient 0.01. Both episode termination and timeout end the finite-horizon return at that point. Only the final checkpoint is evaluated.

## Inputs and comparison

The Teacher's 32-dimensional code consists of 9 explicit object IDs and 23 learned features. The IDs of the one goal object and of the first and second input objects of up to 4 rules are divided by 156 and placed first. After them come the values obtained by passing each rule through the same MLP, summing, and combining with the goal. The learned rule features and the policy's object-match channels are invariant to rule order. The actual environment applies rules sequentially, so there is a limitation when rules that differ only in order must be distinguished.

The Actor and V share the empty space·wall·object cells in view, the match flags for the goal and rule input objects, and the learned features. The full map and the coordinates of the actual objects are not given. The policy does not receive all original colors and types in view as separate channels, so this experiment is limited to models that use this representation.

| Method | Training and evaluation input |
|---|---|
| teacher | During training, rules are masked with 10% probability per episode. At evaluation the actual rules are given. |
| goal | Trained separately from scratch with the same architecture. Only the goal is ever given. |
| masked | All rules are masked when evaluating the Teacher. |
| swapped | Only the Teacher input is replaced with the rules of the other task of the pair. |
| slots_only | The answer object IDs are kept and the 23 learned features are replaced with their rule-masked values. |
| learned_only | The goal ID and learned features are kept and the 8 rule input object IDs are masked. |

The two partial replacements are combinations that may not have appeared in training. Comparing with a model that uses only a fully learned latent requires separate retraining. The operation that rounds IDs for comparison is also sensitive to small errors in a continuous FM output.

## Reproduction

[Implementation](../src/icrl_bench/learners/ppo/xland.py) · [training](../tools/train_xland_teacher.py) · [evaluation](../tools/eval_xland_teacher.py) · [aggregation](../tools/report_xland_teacher.py)

Add the xland optional dependencies to the existing project environment and prepare the task files of the [previous diagnosis](icrl_pilot.md). Run the commands below in an environment with a GPU assigned.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$PYTHONPATH"
python tools/prepare_xland_ppo.py
for seed in 42 43 44; do
  for arm in teacher goal; do
    python tools/train_xland_teacher.py --arm "$arm" --seed "$seed" || exit 1
  done
done
python tools/eval_xland_teacher.py
python tools/report_xland_teacher.py
```

When training is re-run, the config and learner hashes are checked and the model, optimizer, environment and random state are restored. The 95% intervals first average training seeds and evaluation repeats and then resample ID·OOD tasks, or same-goal pairs, with replacement 10,000 times. Uncertainty over training seeds is not estimated separately.

[Result summary and per-seed aggregation](../runs/xland_teacher/eval-920/summary.csv) · [per-episode metrics](../runs/xland_teacher/eval-920/curves.csv) · [raw data](../runs/xland_teacher/eval-920/trials.csv) · [confidence intervals of differences](../runs/xland_teacher/eval-920/paired_intervals.csv)

## 3-seed results

The mean per-episode Return and the sum over 20 episodes are shown. There are no cost or budget constraints.

|Split|Condition|Return|Success rate|Cumulative Return|Cost|Violation rate|
|---|---|---:|---:|---:|---:|---:|
|ID|teacher|0.6816|82.88%|13.632|—|—|
|ID|goal|0.5179|64.69%|10.358|—|—|
|ID|masked|0.4763|58.68%|9.526|—|—|
|ID|learned_only|0.3600|41.00%|7.201|—|—|
|ID|slots_only|0.6180|77.57%|12.360|—|—|
|OOD|teacher|0.4359|60.31%|8.718|—|—|
|OOD|goal|0.3198|46.21%|6.396|—|—|
|OOD|masked|0.2829|40.76%|5.658|—|—|
|OOD|learned_only|0.0932|12.69%|1.863|—|—|
|OOD|slots_only|0.3384|48.72%|6.768|—|—|
|paired|teacher|0.8284|94.94%|16.568|—|—|
|paired|goal|0.6290|81.54%|12.580|—|—|
|paired|masked|0.5668|73.51%|11.337|—|—|
|paired|swapped|0.5593|65.32%|11.185|—|—|
|paired|learned_only|0.3572|42.26%|7.144|—|—|
|paired|slots_only|0.7813|92.99%|15.626|—|—|

In ID, the success-rate difference was +27.76%p on the 172 tasks without the goal object and −1.41%p on the 84 where it already exists. The conditions that mask the rule IDs and the learned coordinates separately were not retrained, so they diagnose input dependence only. This experiment alone cannot decide the effect of history-based adaptation or of FM.
