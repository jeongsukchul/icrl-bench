# Symbolic Alchemy · E11 and E12

Pre-registered plan · Teacher comparison · Inference and policy switching · Graph

It reads the task, estimate, student and rl modules of P9 and control.npz. New checkpoints are written to a folder separate from the original P9. Training does not overwrite existing seed folders. The training-only CLI is train.py SEED and the evaluation-only one is assess.py SEED. For the currently saved artifacts, seeds 42·43·44 were assigned to V100 4·5·6 respectively and the six methods were trained in parallel within each seed. For GPU operation, the device and locks are checked through gpu.sh in the experiment folder. Official Alchemy replay runs on CPU.

In the saved per-task raw data out/{seed}/eval.npz, the axes of reward, action, outcome, before, after and resolved are 9 interventions × 6 methods × ID / order OOD × 8 / 48 initial candidates × 32 order-and-noise repetitions × 48 true rules × 10 episodes. For point estimators, the three kinds of switching are identity controls. Of the 9 conditions, those three are deduplicated in the tables. The rest are kept as is even when results are the same. Cost and budget are not defined and are not stored. The mask and resolution rate on the info side use the remaining rules, and the true rule index is used only by the environment and the oracle control. The exchange control takes the public evidence of an independent rollout laid out with a different rule number.

To verify the saved data and regenerate the reports, run the commands below from the icrl-bench top level. These commands do no additional training or network access.

```bash
source runs/track_a_1215/alchemy_e11_1217/env.sh
"$PY" "$REPO/studies/alchemy/check.py"
( source official.sh && "$PY" "$REPO/studies/alchemy/replay_native.py" )
"$PY" "$REPO/studies/alchemy/report.py"
"$PY" "$REPO/studies/alchemy/plot.py"
```

W&B is used locally only. wb.py SEED train eval diagnostic reads the originals on completion and skips verified runs. The arms of each verdict and how to view per-episode graphs are given in the corresponding result report. Among the earlier Fable reviews, the first attempt at the result review produced no output, so it was re-reviewed with abbreviated metrics.
