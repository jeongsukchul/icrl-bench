# Archive of past code

[20261214](20261214/) preserves the code and configs from just before the cleanup around DarkPoint. It also includes the uncommitted changes of that time. The [moved list](moved.txt) gives the paths removed from the main tree. The shared files of that time are archived too, so that the past code can reference the shared implementation it used.

| What to find | Location |
|---|---|
| Old run commands and dependencies | [README of that time](20261214/README.md), [pyproject.toml](20261214/pyproject.toml) |
| Past CRAX and XLand runners | [tools](20261214/tools/) |
| F1TENTH, RMA, GMMVI, CRPO, XLand | [library](20261214/src/icrl_bench/), [configs](20261214/configs/) |
| ROS deployment | [deploy](20261214/deploy/) |
| Previous tests and design documents | [tests](20261214/tests/), [docs](20261214/docs/) |

Check integrity with the following command from the repository root. To reproduce a past experiment, copy the archive into a separate working directory and use the `src` and `tools` of that copy. The F1 commands of that time are provided by the install configuration of the archive.

```bash
(cd archive/20261214 && sha256sum --check --quiet SHA256SUMS)
```

Experiment results, weights, the external CRAX code, virtual environments and credentials were not copied into the archive. The original paths must be given separately. The default tests and code checks exclude this directory.
