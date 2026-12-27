"""Post-hoc paired task contrasts for the nested Experiment C goal sets."""
import csv
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "runs/experiment_c/controls"
    data = {}
    budgets = {}
    with (root / "trials.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] not in ("fm", "gaussian"):
                continue
            split, t = row["split"], int(row["task"])
            budget = float(row["budget"])
            assert budgets.setdefault((split, t), budget) == budget
            assert int(row["eval_seed"]) == 2026121303
            key = split, row["method"], int(row["modes"]), int(row["estimator_seed"]), t, int(row["k"])
            assert key not in data
            data[key] = float(row["reward"])
    rng = np.random.default_rng(42)
    with (root / "mode_contrasts.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow("split,modes,minus_modes,delta_return,lo95,hi95,seed42,seed43,seed44,k1_5,k6_20,wins,ties,losses".split(","))
        for split in ("ID", "OOD"):
            index = rng.integers(32, size=(10000, 32))
            delta = {}
            for m in (1, 2, 4):
                values = np.array([data[split, method, m, seed, t, k]
                                   for method in ("fm", "gaussian") for seed in (42, 43, 44)
                                   for t in range(32) for k in range(1, 21)]).reshape(2, 3, 32, 20)
                delta[m] = values[0] - values[1]
            for m, base in ((1, 0), (2, 0), (4, 0), (2, 1), (4, 1), (2, 4)):
                d = delta[m] - delta.get(base, 0)
                totals = d.sum(axis=-1)
                tasks = totals.mean(axis=0)
                ci = np.quantile(tasks[index].mean(axis=1), [.025, .975])
                numbers = [tasks.mean(), *ci, *totals.mean(axis=1),
                           d[..., :5].sum(axis=-1).mean(), d[..., 5:].sum(axis=-1).mean()]
                out.writerow([split, m, base, *np.round(numbers, 4), (tasks > 0).sum(),
                              (tasks == 0).sum(), (tasks < 0).sum()])


if __name__ == "__main__":
    main()
