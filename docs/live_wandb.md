# DarkPoint live W&B logging

In the `icrl-bench` project on the local server, select the `source=live` tag. The [existing offline records](offline.md) are a separate snapshot. The ID for automatic logging is generated from the config and seed, so restarting the same experiment appends to the same log, and an independent repetition changes the seed or the study name.

## First-time authentication

Run the command below in an interactive shell on the server. Enter the [local account's API key](http://127.0.0.1:8080/authorize) only at the prompt.

```bash
python3 ~/sukchul/icrl-bench/tools/login_local_wandb.py
```

Only a local key whose authentication has been verified is saved to `~/.config/icrl-bench/local-wandb.key` with permission 0600. Live collection and offline import share this key. The cloud login is kept. Check the authentication state with `~/.local/share/icrl-wandb-server/import-runs --check-login` and use `--login` only when replacing the key.

## Time axis of evaluation charts

In the personal workspace of `icrl-bench`, the ID and OOD sections have the X axis set to `axis/episode`. If you had existing charts open, refresh. With K=20 each curve runs from 1 to 20. W&B Step is the logging order. Offline collection logs evaluation first and live collection appends evaluation last, so comparing by Step puts the two curves far apart. If you create a new workspace or an individual panel has its own axis setting, select `axis/episode` for the X axis. Metrics by training amount are distinguished as `eval_ID` and `eval_OOD`.

## Scope of operation

On the current server, `icrl-live.service` runs as a process separate from training. The default watched folders are the repository's runs and the mirror in the local W&B working directory. Studies whose names start with darkpoint, paired_darkpoint, teacher_dims or crax_darkpoint are watched. Register new remote paths in `~/.local/share/icrl-wandb-server/live/mirror.sh`. The currently registered remote experiments are A6000 paired/strict and Blackwell teacher_dims_1214 and vanilla_1600. If the SSH connection drops, that socket must be reconnected. The key is not forwarded to the GPU servers.

- The local watch period is 15 seconds and the remote log collection period is about 1 minute. After account authentication, watched files are read from their first row.
- `icrl-offline-sync.timer` additionally checks local DarkPoint results, such as the multimodal experiments, every 15 minutes. If a live Run with the same study, method and seed exists, the snapshot upload is skipped. XLand is included only in manual import. The user services run while the user session and the local server are running.
- train, archive and validation are separated. eval_ID and eval_OOD are per-checkpoint metrics, and ID and OOD are per-episode curves of the final evaluation. violation_prefix is the cumulative fraction of over-budget episodes and any_violation is the fraction of tasks that went over at least once.
- Files fetched from remote servers are limited to config, metrics and evaluation JSON and completion info. Only numbers and allowed settings are logged to W&B. Replay and models are not transferred.
- In the status file, waiting means waiting for authentication, starting the worker is starting, streaming the worker is running, and finished logging has ended. Check actual receipt on the run page.

```bash
systemctl --user status icrl-live.service icrl-live-mirror.timer icrl-offline-sync.timer
cat ~/.local/share/icrl-wandb-server/live/status.json
journalctl --user -u icrl-live.service -u icrl-live-mirror.service -n 20
```
