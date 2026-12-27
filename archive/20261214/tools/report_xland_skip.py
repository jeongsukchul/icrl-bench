"""Compare the original 64-input agents with matched 128-input diagnostics."""

from pathlib import Path

import numpy as np
from plot_xland_posterior import plot
from report_xland_posterior import SEEDS, TEACHER, main
from report_xland_teacher import write

ROOT = Path("runs/xland_joint")
OUT = ROOT / "skip_comparison"
LABELS = dict(
    direct="History",
    direct_ip="History + IP",
    fm="FM only",
    fm_mix16="FM only ×16",
    fm_skip="History + FM",
    noise_skip="History + noise",
    detach_skip="History + detached FM",
)


def report():
    main(ROOT, list(LABELS), SEEDS, joint=True, output=OUT, models={"fm_mix16": "fm"})
    plot(OUT, joint=True, labels=LABELS)
    rows = []
    for split in ("ID", "OOD"):
        with np.load(TEACHER / f"{split}.npz") as d:
            present = (d["objects"] == d["goals"][:, None, 1:3]).all(-1).any(-1)
        for name in LABELS:
            for seed in SEEDS:
                with np.load(ROOT / name / str(seed) / f"{split}.npz") as f:
                    r = f["history_return"]
                    for group, mask in [("present", present), ("absent", ~present)]:
                        rows.append(
                            dict(
                                split=split,
                                group=group,
                                method=name,
                                seed=seed,
                                tasks=int(mask.sum()),
                                reward=r[mask].mean(),
                                success=(r[mask] > 0).mean(),
                                cost="NA",
                                violation="NA",
                            )
                        )
    write(OUT / "by_goal.csv", rows)


if __name__ == "__main__":
    report()
