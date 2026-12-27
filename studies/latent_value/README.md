# Latent error and decision value

[Registered comparisons](../../research/protocols/20261218_latent.md) · [Design review](../../research/protocols/20261218_latent_addendum.md) · [Local reports](../../runs/track_a_1215/latent_value_1218/REPORTS.md)

The initial evaluations run in the frozen runtimes from the earlier studies. Each V100 worker checks device ownership and acquires both existing GPU locks. E09 reconstructs one matched draw from the recorded histories. E17 uses the policy weights from E15 with independent order and noise. The dynamic program integrates over legal continuations of the observed prefix and possible public outcomes. Qπ conditions on the same latent bank and integrates out the future policy draws. E10 waits for E04 verification and uses a separate holdout.

## Local verification

From the repository root with the f1 Python environment, these commands check the saved results without connecting to W&B or dispatching GPU work.

```bash
python -B -m unittest discover -s studies/latent_value
python -B studies/latent_value/decision.py
python -B studies/latent_value/analyze.py E09 E17
```

The report index lives under runs/track_a_1215/latent_value_1218. The E10 queue writes status.json every 20 seconds before the E04 review. The launch log is logs/queue.log. A STOP file in that directory prevents new assignments. Running workers keep their slots until completion. Results are stored per seed and split. Completed E10 reports use the same local chat and W&B project as E04. A separate ledger prevents repeat delivery.

The original launch used tasks 42–46 for E09 and 42–44 for E17, with one process per idle V100. E09 uses direction.py, controls.py and check_actor.py. For E17 the command sequence is branches.py, policy.py and decision.py. The paths module resolves the frozen inputs. The registration and checksums are in the protocol and reports. E10 runs via watch.sh and dispatch.py. The device runner for E10 consumes the final E04 checkpoints. The existing local chat ledger is shared only by thread binding, with independent acknowledgement states.

The E10 validation replay uses the existing E04 holdout and records no new experimental results. The main E10 comparison uses the fresh evaluation seed 2026122210. Task-level intervals are primary and donor-pair intervals are supplied as an additional dependence check. When the previous episode ended early, the stale condition uses the last valid refresh from that episode.

## E18

[Protocol](../../research/protocols/20261218_handoff.md) · [Cross-device checks](../../research/protocols/20261218_handoff_check.md). Run overnight.py from the project root with the f1 environment. It checks both earlier estimator inputs on seed 42 before assigning the remaining seeds to idle V100s. Each job owns a GPU lock and an experiment lock. E18-status.json is separate from the E10 gate. The E18-stop file disables new assignments. The check_handoff.py worker uses saved frames on an idle device. check_handoff_inputs.py verifies original action streams on CPU and reconstructs held-out layouts for the final audit. Logs, verification records, the delivery ledger and split outputs live in runs/track_a_1215/latent_value_1218. The same local report process generates episode curves and publishes them to the local project after verification.

During the authorized Dec 18 overnight run, night_status.py writes a local night.md every minute. It retires on completion or by 11:30 KST. It watches the existing E10 and chat sessions, restores an outdated report index and respects the project STOP and PAUSE files. It does not create training jobs. The E18 offline checks used V100 6 for fixed-history validation, and CPU for budget, layout, PRNG and action reconstruction.
