# Local experiment records and W&B comparison

[DarkPoint live run setup](live_wandb.md)

## Comparing per-seed results in the official W&B UI

The [DarkPoint pipeline review guide](darkpoint_pipeline_review.md) gives the filters and verification commands for the general and multimodal variants.

In an SSH terminal on the server, the first command checks the file count and the second manually reflects the full snapshot. Authentication reuses the [local key shared with live W&B](live_wandb.md). DarkPoint runs in progress are synced automatically, so this does not need to be run every time.

```bash
~/.local/share/icrl-wandb-server/import-runs --check
~/.local/share/icrl-wandb-server/import-runs --refresh
```

On an external PC, keep the tunnel open with the command below and open the `icrl-bench` project in [local W&B](http://127.0.0.1:8080).

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 7777 user@SERVER_ADDRESS
```

1. In Runs, select `snapshot=current` and `task=DarkPoint` or `task=DarkPoint-Multimodal`. The general variant can be narrowed with `study=darkpoint_strict`, `seed_role=training`, and the multimodal one with `job=evaluation`, `modes=2` and so on.
2. Select **Group by → Group**. For example, other training seeds with the same settings as `DarkPoint · strict · fm_sample · seed 42` are grouped together. The identifier at the end of the group name distinguishes detailed settings such as evaluation seed and candidate count. Methods can be narrowed with `method=fm_sample` and so on.
3. When comparing at matched training amount, look at `eval_ID` and `eval_OOD` separately against total transitions. The `ID` and `OOD` curves are each run's last evaluation, so the checkpoints can differ.

`seed_role=estimator` is an estimator seed, `fixed` a fixed control, and `aggregate` an already aggregated result. The full names and groups are in run_groups.csv. The import command uses only the W&B files of the current index.json. If the same ID exists on the local server, only the name, group, job type and tags are updated, and earlier snapshots are not sent in bulk.

## Viewing as HTML

1. In VS Code Remote SSH, download `outputs/offline/index.html` and open it in a local browser. A regular browser that can run JavaScript is required. The charts and numbers are embedded in the file.
2. Choose Study → Data → Seed and select up to 6 on the left. Hovering over a curve shows the nearest x and value of each record. If training amounts differ, check the legend and the warning.
3. In the numeric table below, pick one condition and check the parameters, raw data path and W&B file location. Selected data CSV exports the unrounded numbers of the currently selected curves. Ratios in the CSV are in the 0–1 range.

To view a page that refreshes on the server, open only the report folder with the command below from the project root and forward 8765 to local in the VS Code Ports tab. Connect to http://127.0.0.1:8765/ in a local browser. Close with Ctrl+C when done.

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory outputs/offline
```

## Refreshing

Run in the project environment. HTML and CSV need only NumPy. Producing W&B records as well requires the W&B SDK. In a new environment, install the project's logging extra dependencies. After installation, the `icrl-offline` command can be used instead of running the module.

```bash
# Save current data as HTML, CSV and W&B offline files
PYTHONPATH=src python -m icrl_bench.tracking.offline

# Refresh only the page and CSV, without W&B records
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only

# Refresh files every 60 seconds. Reload in the browser
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only --watch 60

# Extract a specific study to a separate folder
PYTHONPATH=src python -m icrl_bench.tracking.offline --study darkpoint_strict --output outputs/strict
```

It does not attach to a training Python process; it reads logs stored locally. Information not copied from remote does not appear. W&B runs only in offline mode and nothing is uploaded to the cloud. Within the same project, only records whose content changed are kept as a new snapshot. The full list including past snapshots is snapshots.json. Check the current comparison targets against index.json. After an HTML-only refresh, the wandb path of a changed condition may be empty until new W&B records are created.

## Interpreting the data

|Group|Horizontal axis and meaning|
|---|---|
|train|Environment transitions, optimizer updates or epochs recorded by each training log|
|eval_ID, eval_OOD|Cumulative Return, mean Cost and episode violation rate of K episodes by total transitions including preparation cost|
|ID, OOD|Adaptation curve for k=1,…,K at the most recent evaluation of each condition|
|ID_reset, OOD_reset|XLand control that resets history every episode|

- metrics.csv holds the numbers of all curves. Per-task originals remain in by_trial inside DarkPoint's evaluation JSON, in trials.csv next to curves.csv for the controlled experiment, and in the ID/OOD NPZ for XLand. The XLand Teacher reads evaluation from the eval-920 folder of each study.
- The cumulative episode violation rate is the fraction of violations among all completed episodes up to k. The fraction of tasks that violated at least once is a separate metric. Cost and budget for XLand are treated as not applicable.
- M1, M2 and M4 are the number of possible goals. The same estimator can be evaluated under several conditions. The seed is the training or estimator seed; fixed is a fixed control and aggregate is a result with no per-seed distinction in the CSV. darkpoint_decision uses only the full-geometry curves of matched, which passed the audit.
- The current converter supports the DarkPoint, Experiment C and XLand formats of [records.py](../src/icrl_bench/tracking/records.py). Earlier F1 logs and arbitrary external W&B files are not imported automatically. [Description of the earlier common interface](../archive/20261214/docs/icrl_interfaces.md)
