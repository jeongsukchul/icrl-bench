"""Aggregate independent common-prefix diagnostics, resampling whole task pairs."""

import argparse
from pathlib import Path

import numpy as np
from report_xland_teacher import write


def report(folder):
    rows = []
    keyset = ["active", "tv", "disagree", "entropy", "reveal", "js", "symmetric_kl", "w2"]
    files = []
    for seed in (42, 43, 44):
        with np.load(folder / f"prefix-{seed}.npz") as d:
            files.append({k: d[k] for k in keyset})
    a, tv, dis, h, reveal, js, kl, w2 = (np.stack([f[k] for f in files]) for k in keyset)
    assert np.all(np.diff(h, axis=-1) <= 0) and np.all(a[..., 0])
    n = a.shape[1]
    idx = np.random.default_rng(2026121307).integers(0, n, (10000, n))

    def add(metric, values):
        per_pair = values.mean(axis=0)
        low, high = np.quantile(per_pair[idx].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                metric=metric,
                mean=per_pair.mean(),
                low95=low,
                high95=high,
                **{f"seed{s}": values[i].mean() for i, s in enumerate([42, 43, 44])},
            )
        )

    for name, x in [("argmax", dis), ("tv", tv), ("js_nats", js), ("symmetric_kl_nats", kl)]:
        add(name, (x * a).sum((2, 3)) / a.sum((2, 3)))
    add("any_tv_above_half", ((tv > 0.5) & a).any(-1).mean(2))
    add("any_reveal", reveal.any(-1).mean(2))
    add("prior_w2", w2)
    for i in range(h.shape[2]):
        add(f"entropy_bits_{i + 1}", h[:, :, i])
        add(f"w2_{i + 1}", h[:, :, i] * w2)
    write(folder / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
