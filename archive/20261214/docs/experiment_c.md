# Experiment C · Effect of the number of hypotheses in DarkPoint

There are two questions. As the number of possible goals grows, does FM recover the conditional distribution of the Teacher latent better than a single Gaussian? And when those samples are executed with the same policy, does goal reach increase and do budget violations decrease?

## Public information and evaluation scope

It uses the physics, goal test, hazard-zone cost and termination rule of CRAX DarkPoint. The additional public information is the list of candidate coordinates and the position and success flag at up to 5 physics checks per action. The 8 hazard zones are common to all hypotheses. The candidates revealed by the experimenter are a subset of (±x, ±y) and include the answer. The order is not revealed. x and y are each drawn independently from ID [0.55, 0.88] and OOD [0.94, 1.16]. OOD is relative to the estimator training range.

A candidate is kept only if its success test at the observed position matches the actual success bit. The true index of the goal is used only by the simulator, the Oracle and post-hoc verification. Even before a success, failing at another candidate's position removes that hypothesis. All remaining hypotheses have the same dynamics and cost and the same prior, so their conditional probabilities are equal too. The physics state and budget are reset every episode, and the survival mask is kept. The policy does not see earlier Teacher demonstrations.

## Training and selection

The shared Teacher is frozen, and the 18 placement coordinates are divided by 1.5 and encoded into a 32-dimensional z. The estimator input is x, y and the 4-bit survival mask. One of the 15 possible non-empty masks is drawn uniformly, and one answer within it uniformly. Point (MSE), diagonal Gaussian (NLL) and conditional FM (linear-interpolation velocity MSE), which predict the normalized z, are trained on the same samples. Each seed runs 3,000 updates with batch 256. Estimator training uses no additional environment transitions. The three losses are summed in a single optimizer, and the total gradient norm is clipped to 2.

Gaussian and FM use 16 fixed noises per task. FM is integrated with 16 Euler steps. One sample is selected at the start of each episode and every 8 steps. FM selects uniformly; Tilt selects with softmax(V / 0.4053), using a positive sign on the Teacher cost V given the public state and each candidate. This is an experiment that picks riskier hypotheses more often. The selected z is fed to the same stochastic Teacher policy. The Oracle uses the true z.

## Metrics and interpretation

- For each distribution, on 2,048 separate queries, compare the exact conditional distribution Q with the empirical distribution P of the 16 samples. The energy gap is E‖X−Y‖ − ½E‖X−X′‖ − ½E‖Y−Y′‖, with X drawn independently from P and Y from Q. Smaller is better. It also includes the finite-sample error of 16 samples.
- Coverage is the fraction of correct modes that have at least one sample within 25% of the minimum distance between the four centers. 15% and 40% are recorded as well. TV is computed after discretizing into the four balls and the region outside them. The Gaussian given the exact mean and full covariance is for distribution diagnosis only. Moments are matched before range clipping.
- Evaluation seed 2026121303, estimator seeds 42, 43, 44, 32 common tasks per distribution, K=20, H=75. Episode Return is 0/1 for reaching the goal. Cost is the number of physics checks inside a hazard zone. Each task's budget is drawn from [10,50] and applied independently every episode. The cumulative violation rate is the fraction of episodes over budget among those complete so far.
- paired.csv gives 95% intervals obtained by first averaging estimator seeds per task and then resampling the same 32 tasks with replacement 10,000 times. 4-1 shows how much the difference between two methods changes when the number of initial hypotheses goes from 1 to 4. No multiple-comparison correction was applied.
- This is a controlled experiment with one fixed Teacher and additional observations. How often actual DarkPoint history is multimodal, and what effect retraining SCARED has, need separate verification.

## Running

SOURCE is the preparation folder that contains teacher/policy.msgpack and teacher/fit.json. CRAX_ROOT is the parent folder of the crax package.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"
for stage in fit diagnose rollout report; do
  python tools/run_multimodality.py "$stage" --source "$SOURCE" --output runs/experiment_c || exit 1
done
python tools/plot_multimodality.py runs/experiment_c
```

[Config](../configs/studies/darkpoint/multimodality.yaml) · [estimator](../src/icrl_bench/context/estimators/controlled.py) · [environment](../src/icrl_bench/pipelines/controlled.py) · [diagnostics](../src/icrl_bench/evaluation/controlled.py)

## Result files

| File | Contents |
|---|---|
| experiment-c.pdf | Distribution comparison and 20-episode adaptation curves by ID·OOD and number of initial hypotheses |
| means.csv | Seed-mean per-episode Return, cost, violation rate, cumulative values and identification rate |
| curves.csv | Per-seed raw data of the metrics above |
| trials.csv | Per-task Return, cost, budget, violation and number of hypotheses left at termination, for every episode |
| diagnostics.csv | Distribution distance, mode recovery rate, off-support rate and effective sample count |
| paired.csv | Difference between two methods and task-level bootstrap interval |

resolved is the fraction of tasks in which public evidence alone left a single hypothesis. For the Oracle this statistic is measured with the same public filter, but its actual action selection is given the answer from the start. After weighting by the Teacher cost, the distance to the exact posterior can grow. The tilted distribution has a different target, so this is interpreted separately from policy performance.
