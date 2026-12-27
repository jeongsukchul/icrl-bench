# DarkPoint SCARED execution options

`tools/run_crax_fm_scared_tilt.py` and `tools/run_paired_darkpoint.py` use the same learner. Both programs use the existing path when the options are omitted. The examples below apply to a new output folder after selecting one GPU in the [run environment of the README](../README.md).

| Setting | Computation | Comparison condition |
|---|---|---|
| `--execution reference` | CPU replay, existing minibatch code | Default |
| `--execution scan` | GPU replay, up to 64 sequential updates at once | Keeps the existing microbatch unit |
| `--execution shared` | GPU replay, FP32 full batch, encoding shared between TD and online | Fixed to microbatch 32 |
| `--execution blackwell` | Shared encoding, cuDNN BF16 attention and TF32 | Blackwell only. Needs a separate precision comparison |
| `--preserve-microbatch-rng` | Generates dropout, action noise and TD head random numbers in the existing microbatch unit | shared only. Batch size must be a multiple of the microbatch size |
| `--pack` | Computes only short histories and valid critic inputs | shared or blackwell, batch 32 |
| `--async-replay` | Puts collection results directly on the GPU and overlaps storing with training | Needs GPU replay. Checkpoints are written only after storing completes |
| `--no-event-summary` | Removes the 8 reward/cost event summaries from the policy input | Needs a fresh initialization. The frozen estimator's input is kept |

## Example runs

Train plain SCARED with the paper's network width. For a comparison without the extra event summaries, add `--no-event-summary` to both sides. The existing Phase 3D policy used the event summaries.

```bash
python tools/run_crax_fm_scared_tilt.py --arm scared --output runs/darkpoint_speed_v1/seed_42 \
  --seed 42 --total-steps 30000000 --worlds 64 --round-steps 65536 --utd 64 \
  --replay-trials 4096 --eval-every 1000000 --eval-worlds 32 --eval-seed 2026121001 \
  --execution shared --pack --async-replay

python tools/run_paired_darkpoint.py train --source "$SOURCE" \
  --output runs/darkpoint_speed_v1/paired --arm fm_mean --seed 42 \
  --execution shared --pack --async-replay
```

The arms use the same execution options. Budget memory for the maximum needed when processing a batch with many long histories. The execution profile and evaluation conditions are kept in each run's config.json. Before applying this to long training, compare a small run against the precision of the existing path on the same device.

## Lengths and random numbers

* 32 rows are first drawn with the same NumPy RNG. The valid flags of each row must be contiguous from the start. If 24 or more have at most 768 transitions and the total is at most 20,480, the 24 short ones are processed as 769 frames and the 8 long ones as 1,501 frames. Otherwise everything is computed. Rows that do not fit are not redrawn.
* Input statistics, embedding dropout and positional encoding use the original order. Length-based processing happens after that. Attention is not cut at episode boundaries. The next observation of the last transition is preserved and the row order of the Transformer output is restored.
* Action noise and TD head sampling are generated at the original size. The time step the critic receives is t for replay and actor and t+1 for TD. After aligning each input, the same valid positions are used. The 7 discounts and the per-critic reward and cost are kept. PopArt, dual, gradient clipping, Adam and target are each updated once over all 32.
* The default RNG split unit of `--execution shared` is the whole batch. To match the existing 8-row split, keep the microbatch setting at 8 and add `--preserve-microbatch-rng`. The actual computation unit and RNG split unit are recorded in `effective_microbatch` and `rng_microbatch` respectively. Because the floating-point summation order changes, training results are not guaranteed to be bit-identical.
* A policy that uses already-built public inputs, like Phase 3E, has no history Transformer to train. In that case `--pack` compresses only the critic's input in batches whose total valid transitions are at most 35,840. Beyond that, the whole batch is processed.
* `--fm-refresh single` first draws the same categorical index for FM Sample and integrates only the selected noise. `--fm-refresh compact` gathers only the refresh targets of FM Mean in units of 8, 16, 32 or 64. Both options are training-only. Small environment batching is not applied to FM Sample. Evaluation, tilt and experiments that use candidate statistics keep all candidates.

## Training amount and metrics

The Transformer of [paper Table 2](https://arxiv.org/pdf/2509.25582#page=16) with 64 dimensions, 4 layers, 8 heads, batch 32 and K=20, H=75 is used. The 1,000 updates stated in the [public config](https://github.com/moeiniamir/SCARED/blob/4d6ac5bdff7e97d55274e8727e4b13b29acebcfa/crl2_mujoco_config.yaml) and an effective UTD of 64 are different training budgets. UTD is the cumulative number of valid replay transitions used divided by the actual Student collection amount. The excess at one batch boundary is carried into the next round.

To build a separate control with a fixed update count, drop `--utd 64` from the plain SCARED command and use `--updates-per-round 1000 --worlds 20 --round-steps 30000 --eval-every 90000`. Evaluation and final training boundaries cut the round and still apply 1,000 updates to that round, so set the total budget and evaluation period to multiples of 30,000. This control is an approximation of the public training schedule. CRAX's transition accounting and the 4,096-trial replay differ from the public config.

`collection_seconds` in `metrics.jsonl` includes device replay insertion requests and synchronization. `learner_seconds` can also include the first compilation and pending GPU work. `replay_wait_seconds` is the time waiting for storage after updates. Check `packed_updates / learner_updates` as well. Early in training, when replay is filled with long histories, this ratio is small.

## Selection criteria

These are results on a V100 on 2026-12-15 using the same FP32 shared encoding with the acceleration options on and off. Seed 42, late replay, measured after compilation.

| Section | Full computation | Accelerated | Batches used |
|---|---:|---:|---|
| Plain SCARED learner | 33.55 s | 17.01 s | 125 of 131 passed the length limit |
| FM Mean + SCARED from collection through replay storage and training | 16.41 s | 9.63 s | 8,192 transitions, all 50 passed the length limit |

1. In new A/B comparisons, use `--execution shared --pack --async-replay` on both sides. If the same microbatch computation and RNG split as existing runs are needed, start with `--execution scan`. Batches beyond the length limit need the full computation, so check peak memory as well.
2. FM keeps the default `--fm-refresh dense`. The time savings of pre-drawing and partial refresh were 0.6% and 0.8% respectively under this condition.
3. When the same accelerated path was repeated 3 times with 131 updates each, the final parameters matched. Between the full computation and the accelerated one, differences in operation order can accumulate. The policy performance and long-training time of the two approaches need a separate comparison.

## Concurrent runs on NHN B200

When two or more independent jobs are ready at the same time, the [B200 runner](../tools/run_gpu_batch.py) bundles up to four per card and runs them on a dedicated CUDA MPS server. Jobs of very different length, such as training and short evaluation, go into separate bundles. A job left alone runs without MPS. The next bundle starts after every job in the current one has finished.

Specify the job's Python arguments and the JSON file that confirms completion. Use separate output folders per seed. Jobs whose JSON file has a top-level `completed` value of `true` are skipped. Below is an example that runs two evaluations of Phase 3F.

```json
[
  {"name":"probe_donor_s44","args":["run.py","shuffled2","44","--probe"],"result":"evaluation/probe_donor_s44/result.json"},
  {"name":"probe_zero_s44","args":["run.py","fm_sample","44","--probe"],"result":"evaluation/probe_zero_s44/result.json"}
]
```

Load the experiment environment in the working directory and set `CUDA_VISIBLE_DEVICES` to the full UUID of the assigned GPU 1. `--plan` only prints the assignment plan.

```bash
python ../../tools/run_gpu_batch.py jobs.json --status logs/group.json --plan
python ../../tools/run_gpu_batch.py jobs.json --status logs/group.json
```

After acquiring the shared GPU lock, ownership and idle state are checked. If the GPU is already in use, no new job is launched. The runner disables XLA memory preallocation and checks the client PIDs of the dedicated server. Each job's log is written to `<name>.log` in the same directory as the status file. `unverified` means the completion file exists but the MPS connection could not be confirmed. `--require` checks for a prerequisite completion file, and `--before` yields execution if the existing queue has already produced the specified file.

In a short DarkPoint measurement on 2026-12-16, the combined throughput of FM + SCARED relative to the default single run was 1.53x with two MPS jobs and 2.62x with four. This is based on 12,288 valid transitions and 26 updates per job. Four is the largest count measured. The actual completion time of long training depends on per-seed data collection and evaluation time.

## RTX PRO 4500 Blackwell

First assign one job to each available device. If there are more DarkPoint MJX collection or Teacher PPO jobs, pass the same runner `--blackwell-root` with the project path that holds the existing `gpu-<index>.lock` files and the latest `resource_controls/gpu_holds.json`. Only one assigned UUID among 0–3 is used, and at most two run concurrently. The combined throughput of two MPS jobs relative to a single run was 1.69x for MJX collection and 1.74x for Teacher PPO. Both values measure only that section. FM supervised training was 1.04x, so by default it runs one job at a time.
