# XLand · Joint training of the Causal Transformer and the policy

## Comparison

| Model | Policy input code | Auxiliary training |
|---|---|---|
| direct | tanh(h) | none |
| direct_ip | tanh(h) | IP |
| det | tanh(point estimate) | MSE + IP |
| gaussian | tanh(diagonal Gaussian sample) | NLL + IP |
| gmm | tanh(sample from a 4-component diagonal Gaussian mixture) | NLL + IP |
| fm | tanh(output of 32 Euler steps) | conditional velocity regression + IP |

The common inputs are the current 5×5 view, a marker for cells matching the public goal object, and a 64-dimensional code. The direct model has no separate distribution module on the Transformer output. In the latent models a dedicated head is trained. The Transformer, actor and V of every model are initialized identically from the same seed and trained anew. The encoder of the existing z64 Teacher is used only to generate the answer codes. Evaluation does not need the Teacher. The past z64 Teacher and Goal-only differ in observation processing and training settings and are taken only as reference values.

As in the [previous experiment](xland_posterior.md), 81-step summaries, up to 3 tokens per episode, K=20, H=243. In training, when an episode ends the remaining segments are skipped and the next episode starts. The previous summary and past valid tokens are kept, and the task changes after 20 episodes. In evaluation, the same model is also run in a condition where the history is reset at the start of each episode.

## Training

$$
h_i=F_\psi(x_{\le i}),\quad
y^*=\frac{E_{64}(g,\mathrm{rules})-\mu_{train}}{\max(\sigma_{train},0.01)},\quad
u_i=\tanh f_\theta(h_i,\epsilon_i).
$$

$$
L=L_{PPO}+0.1L_{posterior}+0.1L_{IP},\qquad
L_{PPO}=L_{clip}+0.5L_V-0.01 H(\pi).
$$

Only the enabled terms are summed. IP takes the segment code, the type and color of the object currently in front, and the executed action, and learns with two BCEs whether a reward occurs and whether the front cell of the next observation changes. A cell change can also occur from moving and turning.

The sample of each segment is held for up to 81 steps. When PPO recomputes, the code is obtained again with the new parameters from the fixed base noise and the observation record. The noise-conditioned action probability ratio is used, and the full 32-step FM integration is differentiated. GMM fixes the component from collection time and multiplies the probability ratio of the first action once by the selection probability ratio of that component. V targets and advantages are fixed at collection.

512 environments, at most 81 steps at a time, 4 PPO epochs, minibatches of 64 segments, Adam 0.0003, clip 0.2, gradient norm 0.5, γ=0.99, GAE λ=0.95. If the same task continues at the end of a segment, V is bootstrapped even after a reset. The GAE trace is cut at segment boundaries. The bootstrap is set to 0 only at the end of the 20th episode. Training stops at the first 5-collection block where actual valid transitions exceed 30M, so the actual transitions and update counts differ slightly between models. The final model is used. The training cost of the past Teacher is separate.

## Result files

Training seeds 42·43·44, evaluation seed 2026121306, code sample seed 2026121308, 256 tasks each for ID·OOD. There is no constraint, so cost and budget violation rate are NA. The 95% intervals take the mean over training seeds and then resample per-task pairs with replacement 10,000 times.

[Per-seed summary](../runs/xland_joint/summary.csv) · [per-episode curves](../runs/xland_joint/curves.csv) · [raw data](../runs/xland_joint/trials.csv) · [pairwise comparison](../runs/xland_joint/paired.csv)

## Running

The existing XLand split, the z64 encoder and the evaluation key are required. Check for an idle local V100 and assign the job.

```bash
python tools/queue_xland_joint.py --gpus 2 7 5 6
```

## 3-seed results

[Comparison plot](../runs/xland_joint/curves.html) · [summary by presence of the goal object](../runs/xland_joint/by_goal.csv) · [amount of training per model](../runs/xland_joint/compute.csv)

|Split|Model|Return|Success rate|Cumulative Return over 20 episodes|Mean of first 5 episodes|Mean of last 5 episodes|Cost|Violation rate|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|ID|direct|0.5233|63.23%|10.465|0.5014|0.5309|—|—|
|ID|fm|0.4914|60.01%|9.828|0.4842|0.4899|—|—|
|ID|gaussian|0.4628|57.68%|9.255|0.4529|0.4655|—|—|
|ID|det|0.4562|56.28%|9.125|0.4509|0.4536|—|—|
|ID|gmm|0.4844|60.41%|9.688|0.4785|0.4891|—|—|
|ID|direct_ip|0.5293|64.05%|10.586|0.5145|0.5337|—|—|
|ID|direct_reset|0.4890|60.72%|9.780|0.4903|0.4913|—|—|
|ID|fm_reset|0.4801|59.26%|9.602|0.4851|0.4779|—|—|
|ID|gaussian_reset|0.4510|57.51%|9.020|0.4470|0.4495|—|—|
|ID|det_reset|0.4450|54.97%|8.900|0.4493|0.4443|—|—|
|ID|gmm_reset|0.4623|58.82%|9.246|0.4622|0.4607|—|—|
|ID|direct_ip_reset|0.5113|63.12%|10.227|0.5109|0.5091|—|—|
|OOD|direct|0.2745|39.82%|5.489|0.2677|0.2767|—|—|
|OOD|fm|0.2502|36.67%|5.004|0.2483|0.2438|—|—|
|OOD|gaussian|0.2274|33.97%|4.547|0.2233|0.2250|—|—|
|OOD|det|0.2091|31.30%|4.182|0.2097|0.2003|—|—|
|OOD|gmm|0.2445|36.85%|4.890|0.2419|0.2380|—|—|
|OOD|direct_ip|0.2821|40.48%|5.643|0.2725|0.2870|—|—|
|OOD|direct_reset|0.2763|38.67%|5.526|0.2754|0.2740|—|—|
|OOD|fm_reset|0.2756|39.00%|5.513|0.2736|0.2780|—|—|
|OOD|gaussian_reset|0.2495|37.01%|4.991|0.2459|0.2465|—|—|
|OOD|det_reset|0.2346|33.59%|4.692|0.2268|0.2366|—|—|
|OOD|gmm_reset|0.2557|37.86%|5.114|0.2551|0.2568|—|—|
|OOD|direct_ip_reset|0.2995|41.57%|5.989|0.2935|0.3030|—|—|

The success-rate difference between FM and the direct model was −3.22%p in ID and −3.14%p in OOD. In ID, the difference was −0.44%p on the 84 tasks where the goal object already exists and −4.58%p on the 172 tasks where it must be made. In OOD, keeping the FM history lowered the success rate by 2.33%p compared with reset. The existing DarkPoint SCARED combines a policy history updated every step with a code refreshed every 8 steps. The XLand policy does not receive history and the generated code independently. A control that receives both has not been evaluated yet, so the cause is undetermined.

