# Development notes

This is the standalone `icrl_bench` package. Scientific code lives in `src/`;
recipes in `configs/`; ROS integration in `deploy/ros1/`.

Preserve UDR, Reward/Cost GMMVI, PPO/PPO-Lag, CRPO and RMA Teacher/Student training.
New FM/AM inference must remain continuous and bank-free. Existing bank bundles
are compatibility readers only. Do not reintroduce imports of the old simulator,
dated experiment directories, runtime AST/exec patches or private artifact paths.

Keep generated data, logs, models, presentations, host credentials and SSH keys
outside Git. Runs write within their explicit output/workdir. Preserve whole-world
splits and report ID/OOD separately. Record stochastic motor scale explicitly.

Use `python -m unittest discover -s tests -v` on CPU for maintained tests. There
are four test modules; avoid committing one-off experiment checks. Native ROS
NumPy cores under deploy/src are standalone copies of the package runtime and
must stay identical. Preserve upstream notices when exporting runtime code.
