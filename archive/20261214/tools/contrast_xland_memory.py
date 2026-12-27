"""Paired history retention effects, conditional on the three trained seeds."""
import csv
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "runs/xland_joint"
    with (root / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(42)
    with (root / "memory_contrasts.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow("split,contrast,delta_return,lo95,hi95,seed42,seed43,seed44,k1_5,k6_20,cost,violation".split(","))
        for split in ("ID", "OOD"):
            idx = rng.integers(256, size=(10000, 256))
            matrices = {}
            tasks_by_id = sorted({r["task"] for r in rows if r["split"] == split})
            assert len(tasks_by_id) == 256
            task_id = {key: i for i, key in enumerate(tasks_by_id)}
            for row in rows:
                if row["split"] != split:
                    continue
                key = row["method"]
                if key not in matrices:
                    matrices[key] = np.full((3, 256, 20), np.nan)
                matrices[key][int(row["seed"])-42, task_id[row["task"]], int(row["k"])-1] = float(row["return"])
            effects = {}
            for name in ("direct", "direct_ip", "fm", "gmm", "gaussian", "det"):
                effects[name] = matrices[name] - matrices[name + "_reset"]
                assert np.isfinite(effects[name]).all() and (effects[name][:, :, 0] == 0).all()
            effects["direct_minus_fm_reset"] = matrices["direct_reset"] - matrices["fm_reset"]
            effects["direct_minus_fm_retained"] = matrices["direct"] - matrices["fm"]
            effects["retention_direct_minus_fm"] = effects["direct"] - effects["fm"]
            for name, d in effects.items():
                totals = d.sum(axis=-1)
                tasks = totals.mean(axis=0)
                ci = np.quantile(tasks[idx].mean(axis=1), [.025, .975])
                numbers = [tasks.mean(), *ci, *totals.mean(axis=1),
                           d[..., :5].sum(axis=-1).mean(), d[..., 5:].sum(axis=-1).mean()]
                writer.writerow([split, name, *np.round(numbers, 4), "NA", "NA"])


if __name__ == "__main__":
    main()
