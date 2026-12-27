# Local experiment records and W&B comparison

[DarkPoint live run setup](live_wandb.md)

## Comparing per-seed results in the official W&B UI

The [DarkPoint pipeline review guide](darkpoint_pipeline_review.md) gives the filters and verification commands for the general and multimodal variants.

In an SSH terminal on the server, the first command checks the file count and the second manually applies the full snapshot. Authentication reuses the [local key shared with live W&B](live_wandb.md). DarkPoint runs in progress are synced automatically, so this does not have to be run every time.

```bash
~/.local/share/icrl-wandb-server/import-runs --check
~/.local/share/icrl-wandb-server/import-runs --refresh
```

On an external PC, keep the tunnel open with the command below and open the `icrl-bench` project in the [local W&B](http://127.0.0.1:8080).

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 7777 user@SERVER_ADDRESS
```

1. In Runs, select `snapshot=current` and `task=DarkPoint` or `task=DarkPoint-Multimodal`. The general variant can be narrowed with `study=darkpoint_strict`, `seed_role=training`, and the multimodal variant with `job=evaluation`, `modes=2` and so on.
2. Select **Group by → Group**. For example, other training seeds of a setting like `DarkPoint · strict · fm_sample · seed 42` are grouped together. The identifier at the end of a group name distinguishes detailed settings such as the evaluation seed and the number of candidates. Methods can be narrowed with `method=fm_sample` and so on.
3. To compare at matched amounts of training, look at `eval_ID` and `eval_OOD` separately by total transition count. The `ID` and `OOD` curves are the last evaluation of each run, so the checkpoints can differ.

`seed_role=estimator` is an estimator seed, `fixed` is a fixed control, and `aggregate` is an already aggregated result. All names and groups are in [run_groups.csv](../outputs/offline/run_groups.csv). The import command uses only the W&B files in the current index.json. If the local server already has the same ID, only the name, group, job type and tags are updated, and older snapshots are not sent in bulk.

## Viewing as HTML

1. In VS Code Remote SSH, download `outputs/offline/index.html` and open it in a local browser. An ordinary browser that can run JavaScript is required. The plots and numbers are embedded in the file.
2. Pick study → data → seed and select up to 6 on the left. Hovering over a curve shows the nearest x and value of each record. If the amounts of training differ, check the legend and the warning.
3. Pick one condition in the numbers table below and check its parameters, raw data path and W&B file location. Selected data CSV exports the unrounded values of the currently selected curves. Ratios in the CSV are in the 0~1 range.

To view a screen that updates on the server, serve only the report folder with the command below from the project root and forward port 8765 locally in the Ports tab of VS Code. Open http://127.0.0.1:8765/ in a local browser. Close it with Ctrl+C when done.

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory outputs/offline
```

## Updating

Run in the project environment. HTML and CSV need only NumPy. Creating the W&B records as well needs the W&B SDK. In a new environment, install the project's logging extra dependencies. After installation, the `icrl-offline` command can be used instead of running the module.

```bash
# Save the current data as HTML, CSV and W&B offline files
PYTHONPATH=src python -m icrl_bench.tracking.offline

# Update only the screen and CSV, without W&B records
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only

# Update the files every 60 seconds. Refresh in the browser
PYTHONPATH=src python -m icrl_bench.tracking.offline --html-only --watch 60

# Extract a specific study into a separate folder
PYTHONPATH=src python -m icrl_bench.tracking.offline --study darkpoint_strict --output outputs/strict
```

It reads locally stored logs without attaching to the Python processes that are training. Information not copied from remote does not appear. W&B runs only in offline mode and nothing is uploaded to the cloud. Within the same project, only records whose content changed are kept as new snapshots. The full list including past snapshots is snapshots.json. Check what is currently compared against index.json. For conditions changed after an HTML-only update, the wandb path may be empty until new W&B records are created.

## Interpreting the data

|Group|Horizontal axis and meaning|
|---|---|
|train|Environment transitions, optimizer updates or epochs recorded by each training log|
|eval_ID, eval_OOD|Cumulative Return, mean Cost and episode violation rate of K episodes, by total transitions including the preparation cost|
|ID, OOD|Adaptation curve for k=1,…,K from the most recent evaluation of each condition|
|ID_reset, OOD_reset|XLand control with history reset every episode|

- metrics.csv holds the numbers of every curve. Per-task originals remain in by_trial inside the DarkPoint evaluation JSON, in trials.csv next to curves.csv for the controlled experiment, and in the ID/OOD NPZ for XLand. The XLand Teacher evaluation is read from the eval-920 folder of each study.
- The cumulative episode violation rate is the fraction of violations among all complete episodes up to k. The fraction of tasks with at least one violation is a separate metric. XLand cost and budget are treated as not applicable.
- M1, M2, M4 are the number of possible goals. The same estimator can be evaluated under several conditions. The seed is the training or estimator seed; fixed is a fixed control, and aggregate is a result whose CSV does not distinguish individual seeds. darkpoint_decision uses only the full-geometry curves of matched that passed the audit.
- The current converter supports the DarkPoint, Experiment C and XLand formats of [records.py](../src/icrl_bench/tracking/records.py). Old F1 logs and arbitrary external W&B files are not imported automatically. [Common interface](icrl_interfaces.md)
