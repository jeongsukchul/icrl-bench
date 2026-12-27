# Standalone migration

The reviewed standalone code is installed in the original `gym-f1` directory;
the temporary review worktree is removed after verification. This tree contains
current safe-RL, PPO/CRPO, UDR/GMMVI, RMA and continuous FM/AM code, plus ROS1 and
ONNX deployment. Previous files and local Git changes are preserved in the
private sibling history directory. Ignored compatibility links for active
experiments, existing outputs and their logging SDK retain the running jobs'
paths. New training and inference do not depend on those links or old Gymkhana.
Old experiment launchers, fleet/SSH scripts, dated source copies, CLF/CBF/RMA
prototypes, notebooks, one-off tests, figures and generated artifacts are excluded.

## Numerical and architectural boundaries

| Component | Kept | Explicit migration decision |
|---|---|---|
| Native environment | Dynamics, rewards, collision/reset semantics, reference observations | Local vehicle YAML and standalone CSV/spline loader replace original simulator factories |
| PPO/PPO-Lag | GAE, losses, dual/cost aggregation and stabilization | Explicit critic/target/loss hooks replace runtime AST/source rewriting |
| CRPO | Current/previous-rollout objective timing | One trainer with a timing option replaces duplicate training methods |
| UDR / GMMVI | Reward/Cost formulations, cost budget dual, history and update guards | Current consolidated base presets retain multiplier3; teacher continuation uses9 |
| Teacher | Shared encoded context, context-V/action-Q modes, quadrature baseline, n-step targets, noise0.25 | Explicit initialization and frozen physical proposal inputs; no hidden warm checkpoint |
| Student | Causal50x18 history, MLP+ELU, latent MSE, frozen motor/encoder, continuation of the same two critics | Random adapter unless supplied explicitly; initialization source recorded |
| Context proposals | Independent domain-code augmentation | Continuous Uniform draws replace the old Cost20-derived bank; this is an intentional training-recipe change |
| Conditional FM | Gaussian source, observable998D condition, true8D normalized domain target | Train from scratch or supply the reference explicitly; unconditional inputs are expanded with zeros |
| AM / selector | LASER detached lean adjoint, high-cost world tilt, min/mean over heads, H75 | Current continuous posterior reference; no bank lookup, inverse encoder or true deployment parameters |
| Collector noise | Learned motor log_std with explicit stochastic scale | The old functional collector omitted the teacher's0.25 multiplier. New receipts record the actual scale; old datasets are not relabeled |
| Deployment | Native/RMA actor bundles, ONNX, ROS1 gating and causal history | New complete FM/AM exports are bank-free v11; old bank bundles remain read-only compatible |

The default native domain box is ±15% for mass/inertia/steering response/maximum
acceleration and ±25% for four tire coefficients. `teacher.yaml` uses the expanded1
box, ±21% and ±35%. Consequently ID/OOD membership comes from the **saved run's**
domain box, not an implicit global range.

The historical DR14 continuation used frozen Cost20 physical proposals, a fixed
warm policy and a fixed adapter. These are data dependencies, not source-code
dependencies. Reproducing that run requires explicitly supplying the corresponding
saved artifacts. The default self-contained teacher run updates its configured
sampler; `--frozen-sampler-from` disables proposal updates and records the source
checkpoint hash. Its bounds and environment count must match. No current result
is asserted to reproduce archived driving rates solely from these new recipes.

## Validation

The migration checked vehicle parameters against the original loader and track
arrays against the original Raceline/JaxTrack construction. Synthetic closed-track
cases at scales1.0/1.3 in both directions matched **bit for bit**, including length,
widths, yaw and curvature. The comparison is a private migration receipt, not a
permanent test dependency on the old repository.

Maintained tests use analytical returns/sign checks, actual CPU optimizer updates,
checkpoint continuation, state/history retention, collision-stratified whole-world
splits, tamper rejection, JAX/NumPy and optional JAX/ONNX action parity, and an
original-project import blocker. Tiny synthetic tests validate implementation;
they do not establish driving performance or real-vehicle behavior.

Review used the Claude subscription CLI with `--model opus --effort high` and only
Read/Glob/Grep access. The reported execution model was `claude-opus-5-5`.
Private review transcripts, source hashes, migration receipts and historical
artifacts remain outside Git. No hosted message, commit, push or deployment is
part of this cleanup.

## History storage

`tools/archive_history.py` reads a historical workspace and creates a separate
private history root. It excludes active experiment directories and recent/open
files. Logs are gzip-compressed with per-member SHA256 in `index.jsonl`; large
artifacts retain original-relative paths under `artifacts/` through hard links.
The tool preserves original source paths used by old jobs.

Hard links share an inode with the original file. This saves duplicate storage
and survives unlinking the original path, but is **not** an independent backup
against future in-place writes. Treat archived artifacts as immutable. The current
archive summary/index is the authoritative record of which files were included;
recent or open files remain outside the snapshot.

The 2026-11-17 cleanup relocated 684 obsolete, untracked top-level entries from
the live workspace. After approval, 5,578 archived source/configuration files and
two source symlinks were consolidated into one source tarball; every member was
verified against its SHA256 record before the individual files were removed.
Eight license/notice files remain in the archive. Closed-run PID/lock files,
redundant caches and generated build files were also deleted. Logs, results,
checkpoints and existing deployment bundles were retained outside this Git tree.
Live dependency paths and user configuration remain in the historical workspace.

Final checks passed 15 regression tests, static checks and an installed-wheel
import with old-project dependencies blocked. Existing bundle verification
covered 111 contracts and 607 member hashes with no missing or changed members.
The private cleanup report records exact paths, counts and verification receipts.
