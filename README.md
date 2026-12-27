# icrl-bench

A benchmark for one question in in-context reinforcement learning (ICRL): **when does giving a policy an explicit
estimate, or a distribution, of the hidden task help compared with a policy that reads only the interaction history?**
Each task hides a task latent (goal, layout, speed limit, rule set) that stays fixed across the episodes of a trial.
History-only baselines are compared with policies that also read a point estimate, a Gaussian, a Gaussian mixture or
flow-matching samples of that latent, and with privileged Teachers that read the true latent. Some tasks carry a cost
signal and a budget (safe RL).

The repository has four parts with different maintenance levels. Only `src/`, `tools/`, `configs/` and `tests/` are
maintained. `studies/` holds experiment code that expects inputs stored outside the repository, and `archive/` is frozen.

## Tasks

"K x H" is episodes per trial x steps per episode. The task latent is fixed for the whole trial and never observed.

### (a) Maintained package (`src/icrl_bench`)

All of these run on the CRAX MJX physics pipeline, which is **not included** (see [Not included](#not-included-and-known-limitations)).

| Task | Hidden latent | Observation / action | K x H | Cost budget | Defined in / entry point |
|---|---|---|---|---|---|
| DarkPoint (released-protocol variant) | Goal and 8 hazard positions | 23-D proprioception and position, no goal or hazard sensing / 2-D continuous | 20 x 75 | Yes (hazard indicator cost) | `ReleasedDarkPoint` in [scenarios.py](src/icrl_bench/envs/crax/scenarios.py); `--task darkpoint` in [run_crax_multitask_posterior.py](tools/run_crax_multitask_posterior.py), [run_paired_darkpoint.py](tools/run_paired_darkpoint.py) |
| DarkPoint-Multimodal ("experiment C") | True goal among 4 sign-symmetric candidates; 1, 2 or 4 candidates are public; hazards fixed and shared | As DarkPoint | 20 x 75 | Yes | [controlled.py](src/icrl_bench/pipelines/controlled.py), [multimodality.yaml](configs/studies/darkpoint/multimodality.yaml); [run_multimodality.py](tools/run_multimodality.py) |
| SafeVelocity: `halfcheetah`, `ant`, `hopper`, `walker2d`, `humanoid`, `swimmer` | Speed limit, as a fraction of a per-robot base limit | Robot observation plus normalized speed and time / continuous | 10 x 200 (runner default) | Yes (binary over-speed cost) | [velocity_trial.py](src/icrl_bench/envs/crax/velocity_trial.py); `--task <robot>` in [run_crax_multitask_posterior.py](tools/run_crax_multitask_posterior.py) |
| DarkPoint (basic class) | Goal (two lobes) and 2 hazards | 8-D / 2-D continuous | Constructor arguments | Yes | `DarkPoint` in [dark_env.py](src/icrl_bench/envs/crax/dark_env.py); library class, no CLI in `tools/` |
| SCARED Goal1: `safepoint`, `safecar` | Goal, 8 hazards and a movable vase | Robot sensors / continuous | Constructor arguments | Yes | `make_goal_env` in [scared.py](src/icrl_bench/envs/scared.py); library class, no CLI in `tools/`; not verified |

ID and OOD cohorts differ in placement bias (DarkPoint, SCARED Goal1) or in the speed-limit range (SafeVelocity).
[tasks.py](src/icrl_bench/tasks.py) also declares an XLand-MiniGrid spec (20 x 243, no budget), but the XLand
environment and learners are not in `src/`; they exist only in the archive.

### (b) Matched-label suites (`studies/families`)

Small JAX suites with one shared Transformer policy. Task tables are in
[parity_spec.py](studies/families/parity_spec.py) (experiment ids 177-194), [prefix_spec.py](studies/families/prefix_spec.py)
(ids 80-90) and [belief_specs.py](studies/families/belief_specs.py) (E55-E62); worlds are built in
[parity_world.py](studies/families/parity_world.py), [prefix_world.py](studies/families/prefix_world.py) and
[belief_games.py](studies/families/belief_games.py).

| Task | Hidden latent (size) | Action | K x H | Cost | Extra requirement |
|---|---|---|---|---|---|
| SymbolicAlchemy | Chemistry rule (9) | 6 discrete | 10 x 20 | No | `dm_alchemy`, compiled helper |
| DarkPoint, DarkPointCorners | Goal and hazard layout (18) | 2-D continuous | 20 x 75 | Recorded | CRAX, Teacher archive |
| HiddenRoute | Route code (4) | 2-D continuous | 20 x 75 | Recorded | compiled helper |
| Reacher2 / Reacher3 (4, 5, 10 defined, launch disabled in code) | Ordered goal positions (2 per goal) | 2-D continuous | 3 x 200-300 | No | MuJoCo, `dmc_state` (missing) |
| MetaFrozenLake | Map (64-D code) | 4 discrete | 10 x 36 | No | compiled helper |
| XLand | Rule set (64-D Teacher code) | 6 discrete | 20 x 243 | No | `xminigrid`, `icrl_bench.envs.xland` (missing from `src/`) |
| Room10 / Room20 / Room40 | Goal cell (2) | 5 discrete | 40 x 100 / 200 / 400 | No | saved evaluation worlds |
| Push | Task code (2) | 4-D continuous | 10 x 500 | No | Meta-World |
| Navigation | Goal on a half circle (2) | 21 discrete | 40 x 20 | No | registration files only |

**None of these run from a clean clone.** The modules read evaluation worlds, Teacher checkpoints, compiled helpers and
registration files from `runs/` and `research/`, which are not in the repository. Status: defined in the files above;
not verified.

### (c) Original-protocol tasks (`studies/explicit_task`)

| Task | Hidden latent | Protocol | Defined in |
|---|---|---|---|
| Navigation (`navigation-episodic`) | Goal | Per the [study README](studies/explicit_task/README.md): 10,000 trajectories per round, 5 rounds, 100 epochs per round, 40 evaluation episodes on 100 held-out tasks | External ASTEROID clone at commit `95eee5e`, fetched by [setup_original.sh](studies/explicit_task/setup_original.sh) |
| Darkroom (`darkroom-easy`) | Goal | Same | Same |

The second half of that folder (`own_*.py`) reuses the suite tasks of (b) and has the same requirements.

### (d) Archived tasks (`archive/20261214`) - not maintained

F1TENTH-style racing with ROS 1 deployment, XLand-MiniGrid, and earlier CRAX runners. Excluded from tests and linting.
See [archive/README.md](archive/README.md).

## Algorithms

| Name | Category | What it is | Tasks | Entry point |
|---|---|---|---|---|
| Latent Teacher | Privileged reference | Encoder of the true hidden layout or limit feeds actor and critics; PPO with a cost critic and a Lagrange multiplier | (a) DarkPoint, SafeVelocity | [native_latent_teacher.py](src/icrl_bench/context/native_latent_teacher.py); `run_crax_multitask_posterior.py --stage teacher` |
| SCARED | History-only baseline, RL | JAX port of the SCARED sequence encoder, actor and twin critics with a Lagrange dual; off-policy on a replay of whole trials | (a) DarkPoint, SafeVelocity | [learners/scared](src/icrl_bench/learners/scared/learner.py); `--stage scared_b32` or `scared_b8`; `run_crax_fm_scared_tilt.py --arm scared` |
| Point estimate (`rma`, `rma_event`) | Explicit latent | History encoder regressed onto the frozen Teacher code (RMA-style); the frozen Teacher actor reads the estimate | (a) | [posterior.py](src/icrl_bench/context/estimators/posterior.py); `--stage adapters`, `--stage rma_online` |
| Gaussian (`gaussian`) | Explicit latent | Diagonal Gaussian over the Teacher code, trained by likelihood | (a) | Same; `--stage adapters` |
| Gaussian mixture (`gmm`) | Explicit latent | Mixture head over the Teacher code | (a) DarkPoint | Same file; arms in [matched.yaml](configs/studies/darkpoint/matched.yaml), [mixture.yaml](configs/studies/darkpoint/mixture.yaml) |
| Flow matching (`fm`) | Explicit latent | Rectified-flow velocity network conditioned on the history; Euler sampling | (a) | [native_direct_z.py](src/icrl_bench/context/estimators/native_direct_z.py); `--stage adapters` |
| Readouts: `point`, `mean`, `sample`, `tilt`, `set` | Explicit latent | How candidate codes reach the policy: single estimate, particle mean, one sample, sample reweighted by the Teacher cost value, or the full set | (a) DarkPoint | [readout.py](src/icrl_bench/inference/readout.py), [spec.py](src/icrl_bench/inference/spec.py) |
| SCARED Student with explicit latent | Explicit latent, RL | SCARED trained from scratch with a frozen estimator's readout as extra actor and critic input; `history` arms feed zeros | (a) DarkPoint | `run_paired_darkpoint.py train --arm <arm> --seed <seed>`; arms in [configs/studies/darkpoint](configs/studies/darkpoint/paired.yaml) |
| PPO Student with FM posterior | Explicit latent, RL | Copy of the Teacher actor and its value networks adapted with constrained PPO on sampled codes; arms `frozen`, `policy`, `joint` (the script describes them as frozen, policy-only and alternating cost-aware FM) | (a) DarkPoint | [native_posterior_ppo.py](src/icrl_bench/learners/ppo/native_posterior_ppo.py); `run_crax_fm_policy.py --arm ...` |
| Experiment C estimators and controls | Explicit latent, references | `point`, `gaussian`, `fm`, `tilt`, `oracle` with a frozen Teacher policy; controls `exact` (discrete Bayes filter), `prior`, `shuffled`, `oracle` | (a) DarkPoint-Multimodal | `run_multimodality.py {fit,diagnose,rollout,report}`; [run_posterior_controls.py](tools/run_posterior_controls.py) |
| DPT | History-only baseline | Transformer policy supervised with expert actions on a fixed archive | (b) | [parity_run.py](studies/families/parity_run.py): `python parity_run.py <seed> <id> DPT` |
| ASTEROID (suite re-implementation) | History-only baseline | Same policy, trained on histories collected by its own rollouts with expert action labels | (b) | `python parity_run.py <seed> <id> ASTEROID` |
| Point, Gaussian, GMM4, FM | Explicit latent | Estimator supervised on the true task code; the policy reads history and the estimate | (b) | `python parity_run.py <seed> <id> <method>`; variants with 1 or 8 samples and a reward-decoding latent (`HT`) in [prefix_run.py](studies/families/prefix_run.py), [belief_train.py](studies/families/belief_train.py) |
| Own-rollout latent arms | Explicit latent | `PointOwn`, `GaussianOwn`, `GMM4Own`, `FMOwn`, a VariBAD-style latent, code-only (`...Z`) and shared-trunk (`Joint...`) variants, with `ASTEROIDRe` as control | (b) | [own_run.py](studies/explicit_task/own_run.py) through `job.sh <gpu> <id> <seed> <arm>...` |
| ASTEROID, DPT (original code) | History-only baseline | Unmodified public PyTorch implementation | (c) | `orig_job.sh <gpu> <asteroid\|dpt> <config> <seed>` |
| Teacher / explicit Student (original protocol) | Privileged reference / explicit latent | Trunk predicts the goal; the action head reads the state and the true goal (`--oracle 1`), its own estimate (default) or a frozen Teacher head (`--frozen 1`) | (c) | [orig_latent.py](studies/explicit_task/orig_latent.py) |
| Teacher reuse arms | Explicit latent | `frozen`, `fm`, `tune`, `res`, `fmres`: point or flow-matching estimate under a Teacher head, optional fine-tuning or history residual | (c) | [orig_latent2.py](studies/explicit_task/orig_latent2.py) `--arm <arm>` |

Entries for (b) and (c) are implemented in the listed files but were not run for this README. PPO-Lagrangian, CRPO,
RMA for racing and GMMVI are named in `NOTICE` and exist only under `archive/20261214`. Baselines of the ASTEROID paper
other than ASTEROID and DPT are not wired in.

## Quick start

```bash
git clone <this repository> && cd icrl-bench
pip install -e ".[dev]"          # Python >= 3.10; add ",cuda" for GPU JAX, ",logging" for W&B

# CPU checks. Tests that need the CRAX runtime are skipped or fail without it.
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
python -m pytest -q -p no:cacheprovider
```

Running an experiment needs the CRAX package and, for the paired study, a preparation folder that holds a trained
Teacher, a rollout archive and a flow-matching estimator (`teacher/`, `archive/`, `models/fm/`). The `teacher`,
`archive` and `adapters` stages of `run_crax_multitask_posterior.py` produce such folders under `--run-dir`; the paired
study validates them and may need the fixed-budget option `--comparison-samples` (not verified).

```bash
export CRAX_ROOT=~/path/to/parent-of-crax
export PYTHONPATH="$PWD/src:$PWD/tools:$CRAX_ROOT"

# Teacher, rollout archive and estimators on one task
python tools/run_crax_multitask_posterior.py --task darkpoint --run-dir ~/runs/darkpoint --stage teacher --seed 42
python tools/run_crax_multitask_posterior.py --task darkpoint --run-dir ~/runs/darkpoint --stage adapters --seed 42

# Paired DarkPoint study: check budgets, fit missing estimators, train one arm, report
python tools/run_paired_darkpoint.py plan    --source "$SOURCE" --output "$OUTPUT"
python tools/run_paired_darkpoint.py prepare --source "$SOURCE" --output "$OUTPUT"
python tools/run_paired_darkpoint.py train   --source "$SOURCE" --output "$OUTPUT" --arm fm_sample --seed 42
python tools/run_paired_darkpoint.py report  --output "$OUTPUT"
```

`prepare` and `train` require exactly one visible GPU unless `--allow-cpu` is given. More detail: [paired study](docs/paired_darkpoint.md),
[experiment C](docs/experiment_c.md), [SCARED speed options](docs/scared_speed.md), [offline tracking](docs/offline.md).

## Repository layout

| Path | Content |
|---|---|
| `src/icrl_bench/envs` | Task definitions on CRAX |
| `src/icrl_bench/context`, `inference`, `imitation` | Teacher, estimators, readouts, auxiliary losses |
| `src/icrl_bench/learners`, `rl` | SCARED and PPO learners, shared networks and advantage estimates |
| `src/icrl_bench/pipelines`, `evaluation`, `tracking` | Rollout collection, study validation, metrics, offline and W&B export |
| `tools/` | Command-line runners, reports and queue helpers |
| `configs/studies/darkpoint` | Arms, seeds and budgets of the DarkPoint studies |
| `tests/` | Unit tests for the maintained package |
| `studies/` | Per-experiment code: `families`, `explicit_task`, `alchemy`, `safe_icrl`, `latent_next`, `latent_value`, `switch_value`, `action_match` |
| `archive/` | Frozen earlier code |
| `third_party/licenses` | License texts of adapted code |

## Not included and known limitations

- **CRAX.** Every task in `src/` imports `crax` at construction time. Only its license is shipped; supply the package
  through `CRAX_ROOT`. `mujoco` is imported by `envs/scared.py` and is not listed in `pyproject.toml`.
- **ASTEROID.** The original-protocol experiments clone the public ASTEROID code and build a separate PyTorch
  environment under `$ICRL_WORK` through `setup_original.sh`.
- **Data.** Research notes, protocols, result tables, checkpoints, replay archives and W&B data are kept outside the
  repository (`runs/`, `research/`, `*.npz`, `*.msgpack` are ignored). Study READMEs link to such paths; those links
  do not resolve here.
- **Missing modules.** Code under `studies/` imports `icrl_bench.envs.xland`, `icrl_bench.learners.ppo.xland`,
  `icrl_bench.pipelines.xland` and `dmc_state`, none of which is in the maintained tree, plus third-party packages
  (`xminigrid`, `dm_alchemy`, `metaworld`, `pybullet`, `pandas`) that `pyproject.toml` does not install.
- **Host-specific scripts.** Shell launchers under `studies/` and `tools/` (`env.sh`, `queue*.sh`, `device.sh`,
  `paired_a6000.sh`) assume one particular machine layout, GPU numbering and Python environment. Read them before use.
- **`NOTICE` paths.** `NOTICE` refers to a former `src/safe_racing` tree; that code now lives only in the archive.
- Some documents under `docs/` and `studies/` may not be in English yet.

## License

MIT, with Apache-2.0 components; see [LICENSE](LICENSE), [NOTICE](NOTICE) and the texts in
[third_party/licenses](third_party/licenses) for file-level attribution (CRAX, Safety-Gymnasium, GMMVI, RSDR, LASER,
LeWorldModel).
