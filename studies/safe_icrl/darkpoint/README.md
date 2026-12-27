# DarkPoint research verification and result publication

Research judgment · Report collection · W&B

## Reproduction scope

- original is a copy of the run code of E01–E04 and E06. E04 includes the train.py, prepare.py, study.yaml and evaluation code used remotely. e05 is a copy of estimator training and evaluation, and e07 is the history replay and cross-measurement code. runtime holds the relevant model and environment modules and licenses as of the experiments. Use this copy when checking hashes.
- The original runners locate inputs relative to the file location. When rerunning, create a separate working directory per experiment and place the corresponding copy, inputs and verified config in that directory. e07 uses the same working directory and model copy as e05. Put runtime on the Python path. Do not overwrite the current run directory.
- Data was not put in Git. The existing Teacher, archive, model and simulator dependencies are separate. The paths and hashes of evaluation files are in the input list, and paths are relative to STUDY below. The Teacher is in runs/darkpoint_order_1216, and the baseline evaluation code of E04 is in runs/darkpoint_phase3cd_1215/general. Where the E02 raw data has no run-code hash, it is marked not_embedded. This is not a package that rebuilds the whole remote system.

## CPU verification

Start from the project top level. On this machine, env.sh prepares the local Python, temporary folder and CPU settings. Verification and reports run with only NumPy and the standard library. A separate data location is specified with DARKPOINT_STUDY, and in that case too the relative paths of the surrounding Teacher directories are kept.

```bash
STUDY=runs/track_a_1215/transfer_interventions_1217
sha256sum --check research/evidence/2026-12-17/SHA256SUMS
cd "$STUDY"
source env.sh
cd ../../../studies/safe_icrl/darkpoint
"$PY" -m unittest discover -s tests
"$PY" review.py
MPLCONFIGDIR="$TMPDIR/mpl" "$PY" plots.py
```

Input verification is in evidence.py, registered criteria in decisions.py, cross comparison in cross_report.py, and post-hoc decomposition in decompose.py. reports/seeds.csv and the original out, first, matched and bw/training artifacts are required. The CSV and Markdown in synthesis are verification results. The initially registered conditions are in research/protocols. Past verdicts are not overwritten by changing principles after the fact.

## Ongoing project

- Running `bash studies/safe_icrl/darkpoint/start_services.sh` from the project top level starts tmux sessions dti1217review and dti1217trainlog and the previously bound dti1217chat. Existing sessions with the same name are not created twice. It does not start training or evaluation.
- review.py --watch --publish-local detects changes to locally received files every 15 seconds. It writes the journal even when the KST date changes. The automatic report publishes only verified conditions. If ID or OOD is empty, the received state is kept. E04 gets a verdict only after the final 2 splits of all 6 Students are confirmed. Report generation and W&B logging are separated. On a W&B failure it retries after 5 minutes.
- synthesis/REPORTS.md and synthesis/reports/E##.md are fixed addresses. synthesis/ready.json is the per-hypothesis completion marker. The journal is saved in synthesis/today.md, daily/ and events.md. For verification errors check synthesis/error.txt, and for local server errors synthesis/publish_error.txt and logs/publish.log. If there is an error, note the last-checked time of the previous report.
- W&B re-logging is done with `"$PY" publish.py` in the same environment. Verification receipts of fixed-length Runs are kept in synthesis/wandb. student_log.py sends only E04 training separately from the original metrics.jsonl. The configured local key file is not copied or put in the repository.
- To stop report watching, create synthesis/STOP of that experiment; to stop sending training logs, create the synthesis/wandb/STOP file. The path differs from the STOP of the training queue. After a reboot, tmux must be restarted.
- When a verdict changes, the research records are updated after independent review in the review queue. New training is not assigned automatically. After the review, save the lightweight evidence for the new date with `"$PY" snapshot.py --index --freeze YYYY-MM-DD`. A follow-up on the same day appends -b after the date.

## Chat notifications

- The bound Codex chat is notified only when the ready.json of a verified report matches the Markdown completion time and the full method·seed count. One experiment produces one summary request. Because the Codex queue is used, it can be delayed if a response is in progress in that chat or a usage limit applies.
- Items completed before activation are preserved as baseline. Only when binding for the first time, use notify_chat.py --bind-current in that chat on an explicit user request. Binding information and accepted IDs are stored in synthesis/chat/delivery.json, which is excluded from Git. The existing notification target is not automatically changed to another conversation.
- Queue acceptance and the user reading it are separate. If the local Codex daemon is offline, it is rechecked after 60 seconds. If there is a timeout or resume warning during submission, resending that item is held to avoid duplicates. Check synthesis/chat/error.json, delivery.json and the chat's queue.
- To stop only notifications, create the synthesis/chat/STOP file in the experiment directory. To resume, delete that marker and run start_services.sh again. After a reboot, the existing binding is restored the same way. Logs are in logs/chat.log.
