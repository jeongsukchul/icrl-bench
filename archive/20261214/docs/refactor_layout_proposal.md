# safe-rl-bench directory design proposal

The proposed repository name is `safe-rl-bench`. The Python package `safe_racing` and the existing CLI are connected through compatibility paths. This document is a design proposal to review before the directory migration.

## Directories

```text
safe-rl-bench/
├── pyproject.toml
├── src/safe_racing/
│   ├── protocols.py
│   ├── envs/
│   │   ├── scared.py
│   │   ├── f1tenth/
│   │   │   ├── racing/
│   │   │   ├── dark_racecar.py
│   │   │   └── continuous_lap.py
│   │   └── crax/
│   │       ├── tasks.py
│   │       ├── dark/
│   │       └── velocity.py
│   ├── learners/
│   │   ├── ppo/
│   │   ├── scared/
│   │   └── auxiliary/
│   ├── domain_randomization/
│   ├── imitation/
│   │   ├── bc.py
│   │   ├── asteroid.py
│   │   ├── safe_ad.py
│   │   └── interaction.py
│   ├── context/
│   │   ├── encoder.py
│   │   ├── normalization.py
│   │   ├── regularization.py
│   │   └── estimators/
│   ├── flow/
│   ├── inference/
│   │   ├── evidence/
│   │   ├── posterior.py
│   │   ├── pool.py
│   │   ├── scoring.py
│   │   ├── selection.py
│   │   └── guidance/
│   ├── controllers/
│   ├── pipelines/
│   ├── runtime/
│   ├── evaluation/
│   ├── deployment/
│   └── assets/
├── configs/
│   ├── environments/
│   ├── learners/
│   ├── domain_randomization/
│   ├── imitation/
│   ├── context/
│   ├── inference/
│   ├── evaluation/
│   └── recipes/
│       ├── f1tenth/
│       └── crax/
├── tools/
├── experiments/
│   ├── research/
│   │   ├── darkpoint_particles/
│   │   └── darkpoint_adjoint/
│   └── archive_index.yaml
├── tests/
├── deploy/ros1/
├── third_party/
└── docs/
```

## Where the existing implementation goes

| Location | Code to move and its responsibility |
| --- | --- |
| `envs/scared.py` | CRAX MJX environments for SCARED SafePoint·SafeCar Goal1. Uses the original Safety-Gymnasium vehicle models, hidden placement, cost budget and Teacher context. |
| `envs/f1tenth/` | The vehicle·track models and factory of the current `env/`, `dark_racecar.py`, `continuous_icrl.py`. Continuous driving uses lap boundaries for measurement and carries over the vehicle and history. |
| `envs/crax/` | DarkPoint·DarkAnt·SafeVelocity and the paper-compatible task factory. Brings in the task names, hidden variables, splits and reset rules from `crax_icrl_tasks.py`, `crax_scared_tasks.py`, `dark_icrl_protocol.py` and `velocity_trial.py`. Also includes `native_dark_pomdp.py`, which solves a fixed task in one episode. |
| `learners/ppo/` | PPO·PPO-Lag·CRPO of `rl/`, `velocity_ppo.py`, `belief_ppo.py`, `native_posterior_ppo.py`. The GAE, cost aggregation and Lagrange update of the PPO family and the Teacher's V/Q and n-step targets are managed in this family. |
| `learners/scared/` | The JAX SCARED and replay update, explicit latent joint training and Teacher KL of `scared_model.py`, `scared_learner.py`, `joint_scared.py`. The PyTorch AMAGO/SCARED original comparison path is reproduced with a separate entry point and the upstream version. |
| `learners/auxiliary/` | The observation-based collision Q ensemble training of the existing `adaptation/fit_critic.py`. Recipes that used this model load that checkpoint explicitly. |
| `domain_randomization/` | UDR, Reward·Cost GMMVI, budget dual, history batch, stabilization and the GMMVI core of `samplers/`. The training domain parameters and the rollout reward·cost aggregation are the connection point between the environment and the sampler. The current DR wiring and default presets are reproduced as they are. |
| `imitation/` | General BC, ASTEROID takeover and demonstration handling, the PyTorch Transformer of Safe AD, and the supervised loss of the interaction predictor. The demo collection of `explicit_icrl.py` and the related `tools/` is composed by `pipelines/`. |
| `context/` | The Teacher encoders of F1 RMA and CRAX, normalization of physics context and vehicle response, MMD·SIGReg·β-VAE and SimNorm. Connects history MLP·CNN·Transformer with deterministic·Gaussian·FM estimators. The FM physics-parameter `theta` target and the frozen Teacher encoder `z` target are recorded in each recipe. |
| `flow/` | Numerical operations shared by estimators and guidance, such as the existing vector field, Euler·Heun integration and adjoint computation. |
| `inference/` | The dynamics·observation models of `latent_dynamics.py`, `native_public_dynamics.py`, `native_interaction_evidence.py`, the feasible interval and importance weighting of `likelihood_context.py`, the cross-step pool of F1 and the cross-episode pool of DarkPoint, V/Q·dynamics scores and candidate selection. The connection point of Lean AM and classifier guidance also lives here. |
| `controllers/` | The prototype driving of `mppi.py` and the privileged path planner of `dark_racecar_expert.py`. |
| `runtime/`, `evaluation/` | JAX rollout, RNG, checkpoint, artifact verification and logging are reused from runtime. ID·OOD task matching, episode and cumulative metrics, and same-state candidate action comparison go in evaluation. |
| `pipelines/` | Composes Teacher training → demonstration collection and data split → Student training → optional FM tilt·guidance → evaluation as recipes. Connects each of the existing runnable offline distillation and online PPO-Lag·SCARED paths. |
| `deployment/`, `deploy/ros1/` | Portable racecar bundle, older-version loader, ONNX export and ROS1 node. The vehicle asset and the path of the license copy for deployment are tracked together. |
| `experiments/` | Run code and reproduction manifests of the DarkPoint ESS/resampling·MH and AS·RAM experiments. The old DR constraint experiments and CLF/CBF are linked so that their archive location can be found from the index. BAM and CFG are guidance options to add in the future. |

## Scores and dependencies

- The Teacher's input includes the privileged context `c` provided by the task, such as the actual goal, obstacles and physics parameters. Depending on the recipe, `c` is used directly or encoded as `E(c)`. The Student actor uses the public observation and the estimated context or history representation. The history seen by the estimator is defined per recipe, such as the observation·action pairs of F1 RMA or the transitions including reward and cost of ICRL. The privileged critic input of asymmetric PPO is provided by the training stage.
- `inference/evidence/` takes observed transitions or contacts as input. The dynamics score is the normalized squared prediction error of complete transitions. The likelihood path computes the log likelihood of the observed cost or contact. `posterior.py` updates the hypothesis weights with this observational evidence, and `pool.py` manages candidate lifetimes and replacement times.
- `inference/scoring.py` reads the Teacher's cost V/Q or the observation-based cost ensemble specified in the recipe. The Q path, which passes the candidate action `a` and the domain hypothesis `z_world` to evaluate separately, keeps both inputs. Head aggregation (min·mean), candidate selection (argmin·median·argmax), and the sign and inverse temperature of tilt are stated explicitly.
- `protocols.py` holds the common data types for observations, transitions and tasks. `pipelines/` composes environments and learners. The JAX unroll and state-carrying functions used by PPO come from `runtime/`. Diagnostics that replay different actions from the same state are called by the evaluation stage. FM estimators and guidance use the numerical code from `flow/`.
- `evaluation/` reads the `K`, horizon, budget and history retention rule declared in the recipe. In each ID·OOD evaluation it matches seeds and tasks across methods and stores per-task episode return, cost, budget and whether a violation occurred. The original budget is applied every episode. It computes per-episode and cumulative Return and Cost, cumulative mean cost and cumulative episode violation rate. The fraction of tasks with at least one violation is a separate metric.

## Migration and verification

1. Identify the code, tests, presets and assets to migrate in the current working tree. Include Git-untracked implementations and the SCARED comparison patches in `tools/patches/`. Build the sources in a new working tree, and let running jobs continue at the current path. Existing checkpoints, logs and data are referenced through a manifest that records paths and hashes.
2. Connect the `safe_racing.train`, `safe_racing.rma.student`, `safe_racing.adaptation.cli` and `safe_racing.export` entry points and the previously documented `tools/` run commands to the new implementation. Record the commit and applied patches of the AMAGO/SCARED original comparison in `third_party/`. Keep `extends` in existing YAML, the public config keys and the checkpoint reading convention.
3. Verify the folder migration first, and handle numerical or training-setting changes as separate changes. In the existing tests and small fixed-seed runs, compare identical initial observations, selected actions and rollout reward/cost, checkpoint resume and bundle reload. Check the split, paired budget, `K`, horizon and history retention rule of the CRAX comparison recipes.
