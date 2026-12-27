# E22 · DarkPoint action variance

[Protocol](../../research/protocols/20261218_action_match.md) · [Readback](../../research/protocols/20261218_action_readback.md) · [Report](../../runs/track_a_1215/action_match/reports/E22.md)

The frozen E05 controller, posterior estimators and E20 development record are local run artifacts. The held-out data are generated with the archived environment in env.sh. No gradients or training are used. The input hashes bind the exact experiment. Keep this directory separate from the archived E20 evaluator.

1. manifest.py creates and checks the held-out worlds. freeze.py records the input hashes before any trial. check_weights.py compares all models with E20.
2. During development, start.sh stages the seed 42 ID replay under the device lock. check_replay.py documents the first prototype difference and depends on the archived prototype. Do not overwrite the receipts for completed studies.
3. run_all.py dispatches the 20 registered seed and task groups through device.sh. Each group has four complete trajectories per task. The action scale in matching.py depends on current public information, fresh calibration noise, and the FM target. Reusing the response as a stand-alone Gaussian sampler would require a replacement target.
4. For offline readback, analysis.py computes the paired comparisons, verify.py reaggregates all prefixes and resamples paired tasks, action_log.py recovers actions within each recorded episode. report.py joins these data with local W&B receipts. Run within the original environment. finish.sh also publishes to the authorized chat and W&B, so use the individual analysis scripts for local checks.
5. In the compressed arrays, actions are indexed by method, task and chronological step. Only indices strictly below the sum of the task's episode lengths count. The prefix ends at the sum of lengths of the first five episodes. Diagnostics are recorded for ActionG and HeadG in that order. A positive scale marks the eligible starts. The fields array labels the final axis. Budget is shared across methods and reset for each episode.
