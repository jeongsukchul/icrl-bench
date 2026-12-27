# ICRL Bench

Study how an agent adapts to a hidden task from interactions across episodes.
The benchmark supports reward-only tasks and tasks with a per-episode cost budget.
The Python package is `icrl_bench`.

| Study | Task and protocol | Training and evaluation |
|---|---|---|
| XLand | Hidden rules, public goal, 20 episodes of up to 243 steps | [Joint PPO](docs/xland_joint.md) · [Frozen posterior](docs/xland_posterior.md) |
| DarkPoint | Hidden goal and hazards, 20 episodes of up to 75 steps, renewed budget | [Paired SCARED study](docs/paired_darkpoint.md) · [Controlled goal ambiguity](docs/experiment_c.md) |
| F1TENTH | Vehicle dynamics, adaptation, safe control and deployment | [Vehicle guide](docs/f1tenth.md) |

## Quick start

Use Python 3.10+ in a dedicated environment. The studies use scripts in this checkout.
CRAX tasks need an external CRAX checkout. Set CRAX_ROOT to the directory containing the crax package.

```bash
pip install -e '.[dev,xland]'
export PYTHONPATH="$PWD/src:$PWD/tools${CRAX_ROOT:+:$CRAX_ROOT}"
python tools/train_xland_joint.py --help
python tools/run_paired_darkpoint.py --help
JAX_PLATFORMS=cpu python -m pytest -q tests/test_icrl_contract.py tests/test_xland_joint.py
```

XLand joint training uses prepared rules and labels. DarkPoint checks provenance of the frozen Teacher,
archive and FM before training. Use the study guides above for the required artifacts.

## Posterior and readout comparisons

See the [matched protocols](docs/icrl_interfaces.md) for the six DarkPoint and four XLand
conditions. Within each task the actor sees the same public features and one latent vector.
Sample and mean use the same 16-candidate design. Existing queues are unchanged.

## Local plots and offline W&B

[Review both DarkPoint pipelines and check the raw trials](docs/darkpoint_pipeline_review.md)

Open `outputs/offline/index.html` in a browser. To rebuild from local experiment records, run
`PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only`. Omit `--html-only` with
the logging extra installed to also write local W&B snapshots.
See the [dashboard guide](docs/offline.md) and [ICRL interfaces](docs/icrl_interfaces.md).

## Evaluate task histories

Pass one split and training seed at a time. The two axes are tasks and episodes.
Budgeted studies pass `costs` with the same shape and one `budgets` value per task.
Reward-only studies omit both arguments.

```python
from icrl_bench.evaluation.episode_metrics import adaptation_curve

curve = adaptation_curve([[0, 1, 1], [0, 0, 1]])
assert curve["cumulative_return_per_episode"] == [0.0, 0.5, 1.5]
```

## Source map

- [Python review guide](docs/icrl_code_review.md) follows the training and evaluation call chains.
- [Task protocols](src/icrl_bench/tasks.py) define the matched trials.
- [Environments](src/icrl_bench/envs/), [pipelines](src/icrl_bench/pipelines/) and [learners](src/icrl_bench/learners/) separate task dynamics, interaction and optimization.
- [Context](src/icrl_bench/context/), [imitation](src/icrl_bench/imitation/) and [inference](src/icrl_bench/inference/) implement latent targets, history models and readout.
- [Evaluation](src/icrl_bench/evaluation/) computes per-episode and cumulative results.

## Compatibility

Existing imports through `safe_racing` resolve to the same modules. Legacy F1 commands remain aliases.
Keep historical run manifests unchanged. See [migration notes](docs/refactor_layout.md) and [NOTICE](NOTICE).
