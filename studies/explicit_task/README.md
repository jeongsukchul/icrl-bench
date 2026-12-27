# Explicit task estimate vs. history-only policy

When does a policy that reads an explicit estimate of the hidden task beat one that reads only the interaction history?
Two sets of experiments live here. Checkpoints, logs, the ASTEROID clone and its Python environment stay outside Git,
under `$ICRL_WORK` (default: a folder named `icrl-own` next to this checkout).

## 1. Original ASTEROID protocol (PyTorch)

Public ASTEROID code at commit `95eee5e`, unmodified: Navigation and Darkroom, 10,000 trajectories per round, 5 rounds,
100 epochs per round, 40 evaluation episodes on 100 held-out tasks. Run `./setup_original.sh` once.

| What | Command |
|---|---|
| Baselines ASTEROID and DPT | `./orig_job.sh <gpu> <asteroid\|dpt> <config> <seed>` (queue: `queue_orig1.sh`) |
| Teacher (action head reads the true goal) | `orig_latent.py --oracle 1` (queue: `queue_orig3.sh`) |
| Explicit student, head trained on its own estimate | `orig_latent.py` (queue: `queue_orig2.sh`) |
| Teacher head frozen, point estimate | `orig_latent.py --frozen 1` (queue: `queue_orig4.sh`) |
| Teacher reuse: `fm`, `tune`, `res`, `fmres` | `orig_latent2.py --arm <arm>` (queue: `queue_orig5.sh`) |
| Side-by-side rollout video | `orig_video.py` |

`<config>` is a file name in the ASTEROID `configs/` folder, for example `navigation-episodic` or `darkroom-easy`.
Every launcher refuses a GPU that already has a compute process.

## 2. Reduced matched-label suite (JAX)

`own_run.py` and the other `own_*.py` scripts train the latent arms on their own online rollouts, using the task
definitions and the ASTEROIDRe baseline in `../families` (`parity_run.py`, `parity_spec.py`). Launch with `job.sh`
and the `queue*.sh` files; `report.py`, `probe_report.py` and `zreport.py` build the tables.

## Limits

- The original-protocol baselines are ASTEROID and DPT only. Other baselines of the paper are not wired in.
- The reduced suite is far smaller than the original protocol (32-wide model, 640 to 1,280 histories, 4,000 updates).
- Seeds 42, 43 and 44 throughout.
