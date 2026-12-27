# DarkPoint live W&B logging

Select the `source=live` tag in the `icrl-bench` project of the local server. The [existing offline records](offline.md) are a separate snapshot. The ID used for automatic logging is generated from the config and the seed, so restarting the same experiment continues the same log; for an independent repeat, change the seed or the study name.

## First-time authentication

Run the command below in an interactive shell on the server. Enter the [API key of the local account](http://127.0.0.1:8080/authorize) only at the prompt.

```bash
python3 ~/sukchul/icrl-bench/tools/login_local_wandb.py
```

Only a local key whose authentication was verified is stored in `~/.config/icrl-bench/local-wandb.key` with mode 0600. Live collection and offline import share this key. The cloud login is kept. Check the authentication state with `~/.local/share/icrl-wandb-server/import-runs --check-login`, and use `--login` only when replacing the key.

## Time axis of evaluation plots

In the personal workspace of `icrl-bench`, the ID and OOD sections have their X axis set to `axis/episode`. Refresh if you had an existing chart open. At K=20 each curve runs from 1 to 20. The W&B Step is the logging order. Offline collection logs evaluation first and live collection appends evaluation last, so comparing by Step puts the two curves far apart. If you create a new workspace or an individual panel has its own axis setting, select `axis/episode` for the X axis. Metrics by amount of training are distinguished as `eval_ID` and `eval_OOD`.

## Scope of execution

On the current server, `icrl-live.service` runs as a process separate from training. The default watched folders are the repository's runs and the mirror in the local W&B working directory. It watches studies whose names start with darkpoint, paired_darkpoint, teacher_dims or crax_darkpoint. New remote paths are registered in `~/.local/share/icrl-wandb-server/live/mirror.sh`. The currently registered remote experiments are A6000 paired/strict and Blackwell teacher_dims_1214 and vanilla_1600. If the SSH connection drops, that socket must be reconnected. The key is not forwarded to the GPU servers.

- The local watch period is 15 seconds and the remote log collection period is about 1 minute. After the account is authenticated, watched files are read from their first line.
- `icrl-offline-sync.timer` additionally checks local DarkPoint results such as the multimodal experiments every 15 minutes. If a live Run with the same study, method and seed exists, the snapshot upload is skipped. XLand is included only in manual imports. The user services run while the user session and the local server are running.
- train, archive and validation are kept separate. eval_ID and eval_OOD are per-checkpoint metrics, and ID and OOD are the per-episode curves of the final evaluation. violation_prefix is the cumulative fraction of episodes over budget, and any_violation is the fraction of tasks that went over budget at least once.
- Files fetched from remote servers are limited to config, metric and evaluation JSON and completion information. Only numbers and allowed config values are logged to W&B. Replay and models are not transferred.
- In the status file, waiting means waiting for authentication, starting means the worker is starting, streaming means the worker is running, and finished means logging has ended. Check on the run page whether data was actually received.

```bash
systemctl --user status icrl-live.service icrl-live-mirror.timer icrl-offline-sync.timer
cat ~/.local/share/icrl-wandb-server/live/status.json
journalctl --user -u icrl-live.service -u icrl-live-mirror.service -n 20
```
