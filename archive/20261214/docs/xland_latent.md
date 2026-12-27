# Verifying rule representation and action ambiguity in XLand

The split, PPO settings and evaluation random numbers of the [first experiment](xland_teacher.md) are used. Training seeds 42·43·44, evaluation seed 2026121306, 256 ID · 256 OOD · 120 diagnostic pairs, H=243, K=20. Each model is trained from scratch on 30,146,560 transitions. The evaluation policy keeps no memory across episodes. Only reward is defined, so Cost, budget and violation rate are not applicable.

## Learned representation

The goal and rule encoder sums the 48-dimensional ReLU outputs of the rules, combines them with the one-hot representation of the goal, and outputs z after applying tanh. d is 32 or 64. There are no coordinates that copy object IDs directly. The policy applies tanh to the inner products between each cell's summed type·color embedding and three 16-dimensional queries built from z. These are concatenated with the 4 cell types and z and passed to the actor and V. The Teacher masks the rules in 10% of episodes during training. The Goal-only model with the same architecture always masks the rules. The observation processing also differs from the previous experiment, so the Teacher versus Goal-only difference within this architecture is compared first.

## When two rules are possible

Two tasks A and B with the same goal and initial objects are run from the same initial placement. The prior is 1/2 each. At each step **one identical action** is applied to both.

- The mixture action is drawn from the arithmetic mean of the two action distributions of the existing Teacher. The action is not chosen according to which rule is actually true.
- The public-information control draws actions from the Goal-only policy, which does not receive the rules.
- The new Teacher replays the actions of the first condition. It is checked that all valid steps and distinguishing times match.

The comparison ends at the first time any of the 5×5 observation, reward or termination flag differs. Until then, the action distributions obtained by plugging the two codes into the same observation are compared. For reporting, the valid steps of a pair are averaged first and the 120 pairs are then weighted equally. Confidence intervals average training seeds and then resample pairs with replacement 10,000 times.

With a fixed placement, two hypotheses and deterministic transitions, a common record is 1 bit and a distinguishable record is 0 bits. The analyst accumulates whether they were distinguished at least once over K episodes. The policy itself is not handed the record. This is not the posterior of a Student marginalized over all rules and unobserved placements. The set of pairs is not a random sample of ID or OOD either.

The distance between the two equiprobable codes and the Gaussian with matched mean and covariance is as follows.

$$
W_2=\frac{\|z_A-z_B\|_2}{2}\sqrt{2-2\sqrt{2/\pi}}.
$$

This is determined analytically for two point hypotheses. It follows the code scale, so it does not indicate which dimension is better or any performance gain of FM.

## Reproduction

For each d, copy the existing split npz to runs/xland_z32 or runs/xland_z64. Give the same root path to training and evaluation.

```bash
d=32
root=runs/xland_z$d
mkdir -p "$root"
cp runs/xland_teacher/{train,valid,ID,OOD,paired}.npz "$root/"
for arm in teacher goal; do
  for seed in 42 43 44; do
    python tools/train_xland_teacher.py --root "$root" --arm "$arm" --latent-dim "$d" --seed "$seed"
  done
done
python tools/eval_xland_teacher.py --root "$root"
python tools/report_xland_teacher.py --root "$root"
python tools/xland_ambiguity.py
python tools/xland_ambiguity.py --goal-only
python tools/xland_ambiguity.py --root "$root" --dim "$d" --reference runs/xland_teacher
for path in runs/xland_teacher/{ambiguity,public_probe} "$root/matched"; do
  python tools/report_xland_ambiguity.py "$path"
done
```

## Experiment results

After evaluating both dimensions, `python tools/report_xland_phase.py` verifies the same initialization·action random numbers and the checkpoint hashes. Success length is averaged only over successful episodes and includes differences in the composition of the successful tasks.

|Split|Representation|Condition|Return|Success rate|Success length|Cost|Violation rate|
|---|---|---|---:|---:|---:|---:|---:|
|ID|existing|teacher|0.6816|82.88%|47.9|—|—|
|ID|existing|goal|0.5179|64.69%|53.8|—|—|
|ID|existing|masked|0.4763|58.68%|50.8|—|—|
|OOD|existing|teacher|0.4359|60.31%|74.8|—|—|
|OOD|existing|goal|0.3198|46.21%|83.2|—|—|
|OOD|existing|masked|0.2829|40.76%|82.6|—|—|
|paired|existing|teacher|0.8284|94.94%|34.4|—|—|
|paired|existing|goal|0.6290|81.54%|61.7|—|—|
|paired|existing|masked|0.5668|73.51%|61.8|—|—|
|paired|existing|swapped|0.5593|65.32%|38.8|—|—|
|ID|z64|teacher|0.5098|59.91%|40.2|—|—|
|ID|z64|goal|0.5156|63.39%|50.4|—|—|
|ID|z64|masked|0.4556|54.63%|44.8|—|—|
|OOD|z64|teacher|0.3204|42.27%|65.4|—|—|
|OOD|z64|goal|0.3062|43.73%|80.9|—|—|
|OOD|z64|masked|0.2576|35.55%|74.4|—|—|
|paired|z64|teacher|0.6820|81.17%|43.1|—|—|
|paired|z64|goal|0.6317|80.33%|57.7|—|—|
|paired|z64|masked|0.5294|66.03%|53.5|—|—|
|paired|z64|swapped|0.5782|69.98%|46.9|—|—|
|ID|z32|teacher|0.5007|59.48%|42.7|—|—|
|ID|z32|goal|0.4936|60.44%|49.5|—|—|
|ID|z32|masked|0.4445|53.20%|44.4|—|—|
|OOD|z32|teacher|0.3111|41.39%|67.0|—|—|
|OOD|z32|goal|0.2980|41.40%|75.7|—|—|
|OOD|z32|masked|0.2532|34.35%|70.9|—|—|
|paired|z32|teacher|0.6593|78.65%|43.7|—|—|
|paired|z32|goal|0.5887|74.72%|57.3|—|—|
|paired|z32|masked|0.5200|63.90%|50.3|—|—|
|paired|z32|swapped|0.5748|69.51%|46.7|—|—|

[Full 20-episode record](../runs/xland_teacher/phase_curves.csv) · [z32 per seed](../runs/xland_z32/eval-920/summary.csv) · [z64 per seed](../runs/xland_z64/eval-920/summary.csv)

## Rule sensitivity on the same record

|Action generation|Evaluated representation|Modal action mismatch|Mean TV|Mean JS (nat)|Fraction experiencing TV>0.5|Remaining uncertainty after 1·5·20 episodes (bit)|
|---|---|---:|---:|---:|---:|---:|
|mixture|[existing](../runs/xland_teacher/ambiguity/summary.csv)|25.64%|0.219|0.098|53.94%|0.242 · 0.044 · 0.014|
|mixture|[z32](../runs/xland_z32/matched/summary.csv)|16.36%|0.148|0.048|40.82%|0.242 · 0.044 · 0.014|
|mixture|[z64](../runs/xland_z64/matched/summary.csv)|19.10%|0.168|0.059|42.64%|0.242 · 0.044 · 0.014|
|Goal-only|[existing](../runs/xland_teacher/public_probe/summary.csv)|20.32%|0.177|0.072|54.29%|0.283 · 0.083 · 0.019|

In the three conditions that replay the mixture actions, the uncertainty is the same by design. The fraction experiencing TV>0.5 is the fraction of repeats whose common record had, at least once, a total variation distance above 0.5 between the two action distributions.

On the 172 ID tasks without the goal object, the success rate was 76.62% for the existing Teacher, 42.15% for z32 and 42.41% for z64. The new architecture has no operation that directly matches the goal against the input objects. A comparison that changes the rule representation and the object matching independently is needed. These results alone cannot decide an advantage of FM or multimodality of the optimal action.

## Does rule information remain

`python tools/xland_rule_probe.py` fits, on the 31,254 training tasks with a single rule, two ridge linear classifiers that separately predict the type and the color of the first input object from the fixed z. The regularization coefficient is 1. On the 134 unseen ID tasks with a single rule, the fraction with both predictions correct is 29.10% for z32, 68.66% for z64, and 1.49% for the most frequent training type·color combination. [Per-seed results](../runs/xland_teacher/linear_probe.csv)

Object information can be read out of z64, but whether the policy uses that information effectively is a separate question. This check does not measure whether the second input, the transformation result or the order of multiple rules can be recovered.
