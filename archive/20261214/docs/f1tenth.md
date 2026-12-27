# F1TENTH training and deployment

Run commands from the repository root. The original safe-racing commands remain available.

## Install and tracks

Python 3.10+ is required for training and FM/AM deployment. The tested numerical
stack is pinned in `pyproject.toml`. Use a dedicated virtual environment for editable installs. For a shared interpreter use the [worktree isolation instructions](refactor_layout.md#local-verification).

```bash
pip install -e .                  # CPU
pip install -e '.[cuda]'          # CUDA12, in an appropriate CUDA environment
pip install -e '.[onnx,logging]'  # Optional export and W&B tools
```

Supply centerline CSVs with `x,y,right_width,left_width` columns. Coordinates
and widths are in meters. Real racing tracks are external data, not downloaded
implicitly or bundled with the code.

```bash
python tools/import_tracks.py /path/to/local/racetracks
export SAFE_RACING_TRACKS="$PWD/data/tracks"
```

An explicit CSV path also works in `environment.map`. Track aliases `aut`,
`esp`, and `gbr` resolve to Spielberg, Catalunya, and Silverstone.

## Safe RL

```bash
icrl-f1-train --config configs/cost_gmmvi.yaml --output runs/cost20_seed1
icrl-f1-train --config configs/reward_gmmvi.yaml --output runs/reward20_seed1
icrl-f1-train --config configs/udr.yaml --output runs/udr_seed1
icrl-f1-train --config configs/crpo.yaml --output runs/crpo_seed1
```

`base.yaml` retains the consolidated PPO-Lag Cost20 default. Reward GMMVI uses
fixed beta=-20; Cost GMMVI uses the existing positive budget-dual beta and scale20.
CRPO defaults to UDR. Set `ppo.safety_bound` explicitly to compare other budgets.
The public rollout names are `rollout_length`, `minibatch_size`, and `ppo_epochs`.

`--updates N` means the **total target update count**, including a resumed run.
Resume uses the same recipe, saved optimizer, sampler, PRNG, history and physical
state. `--initialize` instead starts a new run from policy/critics and carries
the saved PPO-Lag dual/EMA when available.

```bash
icrl-f1-train --config configs/cost_gmmvi.yaml --output runs/cost20_seed1 \
  --resume runs/cost20_seed1/latest.msgpack --updates 400
```

W&B is optional and disabled in the standalone recipes. Enable `wandb.enabled`
and supply the intended entity/project in your local recipe.

## CRAX in-context safe RL

These continuous-control runners use CRAX 0.1.0 and the AMAGO package in
[SCARED](https://github.com/moeiniamir/SCARED/tree/4d6ac5bdff7e97d55274e8727e4b13b29acebcfa).
With the pinned dependencies installed, add the checkout's `amago` directory to
`PYTHONPATH` and apply `tools/patches/scared_episode_cost_mask.patch` to that
checkout for correct episode indexing.

```bash
python tools/run_crax_velocity_scared.py --task hopper --profile paper --run-dir runs/hopper_scared
python tools/run_crax_safe_ad.py --task hopper --run-dir runs/hopper_safe_ad
```

Both runners accept `darkpoint` and the CRAX SafeVelocity agents. Swimmer uses
the CRAX generalized JAX backend. The SCARED paper profile and Safe AD default
to 20 inner episodes of at most 75 steps. ID and OOD evaluation use paired
budgets of 2 and 5 and retain the interaction history across inner resets.

Safe AD follows the paper's Appendix C with a causal RTG/CTG-conditioned
Transformer and continuous action MSE. A native PPO-Lag demonstrator receives
the task descriptor during training. Its successive checkpoints act in
chronological order within each fixed-task trial. To reuse the resulting
demonstrations and their receipt, pass `--dataset path/to/demonstrations.npz`.

## SCARED SafePoint and SafeCar on CRAX MJX

In the CRAX runtime, `tools/run_crax_jax_scared.py --task safepoint` and
`--task safecar` select the SCARED Goal1 tasks. Both load the corresponding
Safety-Gymnasium robot model through the CRAX MJX pipeline. Rollout uses JAX
`vmap` across environments and `lax.scan` across decisions.

The default trial has 20 inner episodes, a 75-decision horizon, five action
repeats of ten physics substeps, and a budget drawn from `[10, 50]`. The robot
and vase state and initial budget are restored at each inner reset. The goal
and eight hazard locations are fixed for the trial. Public inputs have 23
sensor features for Point and 35 for Car, plus the remaining budget in the
SCARED rollout. Train and held-out ID layouts use placement alpha `-0.3`.
OOD uses `+0.3` and `release_test` uses `0.0`.

To use the trial directly, call `safe_racing.envs.scared.make_goal_env` with
`"SafePoint"` or `"SafeCar"`. Use `sample_layouts` to generate tasks,
`initial_physics` to create their reset states, and `step` to emit goal, cost,
and boundary events. The Teacher can read the normalized initial layout via
`task.context(layout)`.

## RMA and continuous adaptation

```bash
icrl-f1-train --config configs/teacher.yaml --output runs/teacher
icrl-f1-student --teacher runs/teacher --config configs/student.yaml --output runs/student
icrl-f1-adapt --workdir runs/adaptation init --student runs/student
icrl-f1-adapt --workdir runs/adaptation collect --cohort ID --seed 391
# Collect additional independent ID seeds until each split has enough collisions.
icrl-f1-adapt --workdir runs/adaptation dataset --seeds 391 392 393 394
icrl-f1-adapt --workdir runs/adaptation critic
icrl-f1-adapt --workdir runs/adaptation flow --updates 32768
icrl-f1-adapt --workdir runs/adaptation am --config configs/am.yaml
icrl-f1-adapt --workdir runs/adaptation evaluate --config configs/evaluation.yaml
```

The teacher recipe uses the expanded1 training box (±21% for mass/inertia/steering
response/acceleration and ±35% for tire coefficients), action-Q critics, n=1024,
noise scale0.25 and frozen log_std. Its 96-update budget is a continuation recipe;
provide `--initialize` for a warm start, or increase the target for a fresh policy.
No private checkpoint is loaded automatically. To reuse an existing physical
GMMVI proposal without updating it, pass `--frozen-sampler-from runs/source`
using a source run with matching domain bounds and environment count.

The Student trains a flattened ELU adapter using latent MSE. It copies and
freezes the Teacher motor, domain encoder, and both Q critics by default.
`student.train_critics: true` enables critic continuation. `--adapter-init`
accepts a saved adapter or Student policy. The default adapter initialization
is random. Teacher/Student cross-context augmentation draws continuous Uniform
domain codes.

FM learns actual normalized ID domain hypotheses conditional on history/current
observations. It starts from scratch unless `--initialize` supplies a conditional
or unconditional reference; the latter is expanded with zero condition weights.
The observed cost critic fits eight separately bootstrapped heads on whole-world
splits containing real collisions. AM tilts toward higher-cost **world hypotheses**
while holding the nominal action fixed. `min`/`mean` only aggregate critic heads.
H75 then samples among continuous hypotheses and runs the frozen motor.

Evaluation configurations use `controller: nominal` or `hypothesis`; the latter
accepts `source`, `reduction`, `selection` and `candidates`. Run separate configs
with `cohort: ID` and `cohort: OOD`. OOD is uniform in an expanded1.4 box conditional
on lying outside the training box. Results never mix the two cohorts.

`--cpu` adaptation fixtures live under `workdir/discarded/cpu`, separate from
canonical models. A Nominal evaluation needs only the Student, not Q/flow files.

## Export and ROS1

```bash
icrl-f1-export --run runs/cost20_seed1 --output runs/native_bundle
icrl-f1-export --run runs/student --output runs/student_bundle
icrl-f1-export --run runs/student --format onnx --output runs/student.onnx
icrl-f1-export --workdir runs/adaptation --source am_mean_seed1 \
  --reduction mean --output runs/continuous_bundle
```

New FM/AM exports use contractv11: frozen Student, observed cost ensemble, flow,
normalization, track and a small pinned inference runtime. They contain no bank
and no training dataset. The exporter compares reloaded and original actions.
ONNX export covers PPO/RMA actors; the full FM/AM selection runtime uses JAX.

Existing contractv1/v2 actors and v3 Students keep standalone NumPy support in
the ROS package. Verified v4–v10 bank bundles remain readable through their own
pinned runtime. New training/export paths never create those older banks.
The ROS node uses the bundle's observation contract and records the action
after command limits into causal history. Existing dry-run and watchdog behavior
is retained; this cleanup does not perform a real-car test.

