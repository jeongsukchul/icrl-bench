"""Aggregate paired XLand evidence probes and independent inventory checks."""

import csv
from pathlib import Path

import numpy as np


def report(root):
    rows = []
    for name in ("trivial-21k", "small-1m", "same_goal/small-1m"):
        with np.load(root / (name + ".npz")) as d, np.load(root / (name + "_plans.npz")) as tests:
            np.testing.assert_array_equal(d["seed"][0], tests["reset"])
            f = d["first_difference"]
            sw = tests["reversal"]
            conflict = tests["disjoint_best"]
            both = (tests["returns"].max(0) > 0).all(0)
            assert np.all(~conflict | (sw & both))
            n = f.shape[1]
            inv = None
            if "/" not in name:
                with np.load(root / (name + "_inventory.npz")) as counts:
                    inv = counts["counts"]
                    assert (np.diff(inv, axis=1) <= 0).all()
            for k in range(1, len(f) + 1):
                alive = (f[:k] == 0).all(0)
                rows.append(
                    dict(
                        dataset=name,
                        k=k,
                        pairs=n,
                        identical=alive.sum(),
                        any_plan_reward_both=both.sum(),
                        preference_reversal=sw.sum(),
                        disjoint_best=conflict.sum(),
                        identical_and_disjoint_best=(conflict & alive).sum(),
                        reset_only_sample_size=None if inv is None else len(inv),
                        reset_only_median_candidates=None if inv is None else np.median(inv[:, k - 1]),
                        reset_only_unique=None if inv is None else int((inv[:, k - 1] == 1).sum()),
                    )
                )
                if k in (1, 2, 5, 10, 20):
                    print(
                        name, k, alive.sum(), sw.sum(), conflict.sum(), both.sum(), (conflict & alive).sum()
                    )
    with (root / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    report(Path("runs/xland_audit"))
