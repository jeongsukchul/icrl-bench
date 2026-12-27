import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from report_xland_teacher import write


def main():
    rows = []
    curves = []
    for name in ("teacher", "z64", "z32"):
        root = Path("runs/xland_" + name)
        if not (root / "eval-920/summary.csv").exists():
            continue
        for arm in ("teacher", "goal"):
            for seed in (42, 43, 44):
                dr = root / arm / str(seed)
                cfg = json.loads((dr / "resume.json").read_text())
                assert (
                    cfg["steps"] == 30146560
                    and hashlib.sha256((dr / cfg["file"]).read_bytes()).hexdigest() == cfg["sha"]
                )
        for split in ["ID", "OOD", "paired"]:
            for arm in (
                ("teacher", "goal", "masked", "swapped")
                if split == "paired"
                else ("teacher", "goal", "masked")
            ):
                r = []
                lengths = []
                for seed in (42, 43, 44):
                    with (
                        np.load(root / f"eval-920/{split}-{seed}.npz") as f,
                        np.load(f"runs/xland_teacher/eval-920/{split}-{seed}.npz") as ref,
                    ):
                        assert np.array_equal(f["keys"], ref["keys"])
                        r.append(f[arm + "_return"])
                        lengths.append(f[arm + "_length"])
                r = np.stack(r).astype(float)
                lengths = np.stack(lengths)
                rows.append(
                    dict(
                        model=name,
                        arm=arm,
                        split=split,
                        mean_return=r.mean(),
                        success=(r > 0).mean(),
                        success_length=lengths[r > 0].mean(),
                        cost="NA",
                        violation="NA",
                    )
                )
                if arm in ("teacher", "goal"):
                    print(
                        name,
                        split,
                        arm,
                        round(r.mean(), 4),
                        round((r > 0).mean() * 100, 2),
                        round(lengths[r > 0].mean(), 1),
                    )
        for c in csv.DictReader(open(root / "eval-920/curves.csv")):
            curves.append(
                dict(model=name, **c, cumulative_cost="NA", mean_cost="NA", cumulative_episode_violation="NA")
            )
    if len(rows) == 30:
        write(Path("runs/xland_teacher/phase_summary.csv"), rows)
        write(Path("runs/xland_teacher/phase_curves.csv"), curves)


if __name__ == "__main__":
    main()
