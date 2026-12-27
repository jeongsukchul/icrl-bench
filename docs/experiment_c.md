# Experiment C · Effect of the number of hypotheses in DarkPoint

There are two questions. As the number of possible goals grows, does FM recover the conditional distribution of the Teacher latent better than a single Gaussian? When the same policy executes those samples, does goal reaching also increase and do budget violations decrease?

## Public information and evaluation scope

The physics, goal verdict, hazard-zone cost and termination rules of CRAX DarkPoint are used. The additional public information is the list of candidate coordinates and the position and success flag at up to 5 physics checks per action. The 8 hazard zones are common to all hypotheses. The candidates disclosed by the experimenter are a subset of (±x, ±y) and include the correct answer. The order is not disclosed. x and y are each drawn independently from ID [0.55, 0.88] and OOD [0.94, 1.16]. OOD is defined relative to the estimator training range.

A candidate is kept only when its success verdict at the observed position matches the actual success bit. The true goal index is used only by the simulator, the Oracle and post-hoc verification. Even before a success, a hypothesis can be removed if it fails at another candidate position. All remaining hypotheses have the same dynamics and cost and the same prior probability, so their conditional probabilities are also equal. The physical state and budget are reset every episode and the survival mask is kept. The policy does not see earlier Teacher demonstrations.

## Training and selection

The shared Teacher is frozen and the 18 layout coordinates are divided by 1.5 and encoded into a 32-dimensional z. The estimator input is x, y and the 4-bit survival mask. One of the 15 possible non-empty masks is drawn uniformly, and one correct answer within it is drawn uniformly. Point (MSE), diagonal Gaussian (NLL) and conditional FM (linear-interpolation velocity MSE), which predict the normalized z, are trained on the same samples. Each seed runs 3,000 updates with batch 256. Estimator training uses no additional environment transitions. The three losses are summed in one optimizer and the total gradient norm is clipped to 2.

Gaussian and FM use 16 fixed noises per task. FM integrates with 16 Euler steps. One sample is selected at the start of each episode and every 8 steps. FM selects uniformly; Tilt selects by softmax(V / 0.4053), using a positive sign on the Teacher cost V computed from the public state and each candidate. This is an experiment that picks high-risk hypotheses more often. The selected z is fed to the same stochastic Teacher policy. The Oracle uses the true z.

## Metrics and interpretation

- On a separate 2,048 queries per distribution, the exact conditional distribution Q is compared with the empirical distribution P of 16 samples. The energy gap is E‖X−Y‖ − ½E‖X−X′‖ − ½E‖Y−Y′‖, with X drawn independently from P and Y from Q. Smaller is better. It also includes the finite-sample error of 16 samples.
- Coverage is the fraction of correct modes that have at least one sample within 25% of the minimum distance among the four centers. 15% and 40% are also recorded. TV is the value discretized into the four balls and the region outside them. The Gaussian given the exact mean and full covariance is for distribution diagnostics only. Its moments are matched before range clipping.
- Evaluation seed 2026121303, estimator seeds 42, 43, 44, 32 shared tasks per distribution, K=20, H=75. The episode Return is goal achievement 0/1. The cost is the number of physics checks that fall inside a hazard zone. Each task's budget is drawn from [10,50] and applied independently every episode. The cumulative violation rate is the fraction of episodes completed so far that exceeded the budget.
- paired.csv first averages estimator seeds per task and gives the 95% interval from 10,000 resamples with replacement of the same 32 tasks. 4-1 shows how much the difference between two methods changes when the initial number of hypotheses goes from 1 to 4. No multiple-comparison correction was applied.
- This is a controlled experiment with one fixed Teacher and additional observations. How often real DarkPoint history is multimodal, and what effect retraining SCARED would have, need separate verification.

## Running

SOURCE is a preparation folder that contains teacher/policy.msgpack and teacher/fit.json. CRAX_ROOT is the parent folder of the crax package.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
for stage in fit diagnose rollout report; do
  python tools/run_multimodality.py "$stage" --source "$SOURCE" --output runs/experiment_c || exit 1
done
python tools/plot_multimodality.py runs/experiment_c
```

[Config](../configs/studies/darkpoint/multimodality.yaml) · [Estimators and rollout](../src/icrl_bench/pipelines/controlled.py) · [Diagnostics](../src/icrl_bench/evaluation/controlled.py)

## Result files

| File | Contents |
|---|---|
| experiment-c.pdf | Distribution comparison and 20-episode adaptation curves by ID/OOD and initial number of hypotheses |
| means.csv | Seed-mean per-episode Return, cost, violation rate, cumulative values and identification rate |
| curves.csv | Per-seed raw data of the metrics above |
| trials.csv | Per-task Return, cost, budget, violation and number of hypotheses remaining at termination for every episode |
| diagnostics.csv | Distribution distance, mode recovery rate, off-support mass and effective sample size |
| paired.csv | Difference between two methods and the task-level bootstrap interval |

resolved is the fraction of tasks where the public evidence alone reduced the hypotheses to one. For the Oracle this statistic is also measured with the same public filter, but the correct answer is provided for actual action selection from the start. After weighting by Teacher cost, the distance to the exact posterior can grow. Because the target of the tilted distribution is itself different, this is interpreted separately from policy performance.
