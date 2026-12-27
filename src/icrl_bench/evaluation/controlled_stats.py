"""Aggregate across estimator seeds, then bootstrap matched evaluation tasks."""

import numpy as np


def resolution(data):
    """Episode-end survivor counts. Each task has a different episode clock."""
    length = data["length"].astype(int)
    counts = data["posterior_count"].T.reshape(*length.shape[:-1], -1)
    ends = length.cumsum(axis=-1) - 1
    if not (length > 0).all() or not np.array_equal(
        ends[..., -1] + 1, data["valid"].sum(axis=0).reshape(length.shape[:-1])
    ):
        raise ValueError("Episode boundaries disagree with trajectory")
    return np.take_along_axis(counts, ends, axis=-1)


def intervals(diff, indices):
    """Rows are tasks. Keep all training seeds paired within the task."""
    stats = diff[indices].mean(axis=1)
    lo, hi = np.quantile(stats, [0.025, 0.975], axis=0)
    return zip(diff.mean(axis=0), lo, hi)


def paired(root, cfg, methods, levels):
    metrics = (
        "cumulative_reward",
        "cumulative_cost",
        "mean_cost",
        "episode_violation",
        "resolved",
        "ambiguous_steps",
    )
    rows = []
    for split in ("ID", "OOD"):
        samples = []
        for seed in cfg["seeds"]:
            with np.load(root / str(seed) / f"drive_{split}.npz") as d:
                r, c = d["reward"], d["cost"]
                v = c > d["budget"][:, None]
                samples.append(
                    np.stack(
                        [
                            r.sum(-1),
                            c.sum(-1),
                            c.mean(-1),
                            v.mean(-1),
                            resolution(d)[..., -1] == 1,
                            d["ambiguous_steps"].sum(-1),
                        ],
                        axis=-1,
                    )
                )
        data = np.mean(samples, axis=0)
        n = cfg["tasks"]
        indices = np.random.default_rng(cfg["eval_seed"]).integers(n, size=(10000, n))
        for a, b in (("fm", "gaussian"), ("fm", "point"), ("tilt", "fm"), ("tilt", "gaussian")):
            diff = data[methods.index(a)] - data[methods.index(b)]
            for level, delta in [*zip(levels, diff), ("4-1", diff[levels.index(4)] - diff[levels.index(1)])]:
                for metric, (mean, lo, hi) in zip(metrics, intervals(delta, indices)):
                    rows.append(
                        dict(
                            split=split,
                            modes=level,
                            method=a,
                            baseline=b,
                            metric=metric,
                            estimate=mean,
                            low95=lo,
                            high95=hi,
                        )
                    )
    return rows
