"""Stratify by initial goal availability, retaining task matching across all three seeds."""

import json
from pathlib import Path

import numpy as np
from queue_xland_joint import JOBS
from report_xland_teacher import compare, write

ROOT = Path("runs/xland_joint")
SEEDS = [42, 43, 44]
ARMS = [arm for arm, s in JOBS if s == 42]


def main():
    results = []
    for split in ("ID", "OOD"):
        with np.load(Path("runs/xland_z64") / (split + ".npz")) as d:
            present = (d["objects"] == d["goals"][:, None, 1:3]).all(-1).any(-1)
        for group, mask in [("present", present), ("absent", ~present), ("all", np.ones_like(present))]:
            blocks = mask.sum()
            indices = np.random.default_rng(2026121309).integers(0, blocks, (10000, blocks))
            for arm in ARMS:
                reward = []
                for seed in SEEDS:
                    with np.load(ROOT / arm / str(seed) / (split + ".npz")) as f:
                        reward.append(f["history_return"][mask].astype(float))
                r = np.stack(reward)
                if arm == "direct":
                    baseline = r
                vs = compare(1.0 * (r > 0), 1.0 * (baseline > 0), indices)
                results.append(
                    dict(
                        split=split,
                        group=group,
                        arm=arm,
                        n=blocks,
                        reward=r.mean(),
                        total=r.sum(2).mean(),
                        success=(r > 0).mean(),
                        cost="NA",
                        violation="NA",
                        delta_vs_direct=vs["delta"],
                        low95=vs["low95"],
                        high95=vs["high95"],
                        **{f"success_{s}": (r[i] > 0).mean() for i, s in enumerate(SEEDS)},
                    )
                )
    write(ROOT / "by_goal.csv", results)
    counts = []
    for arm, seed in JOBS:
        folder = ROOT / arm / str(seed)
        status = json.loads((folder / "status.json").read_text())
        logs = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        assert status["steps"] >= 30000000 and all(abs(row["first_kl"]) < 1e-4 for row in logs)
        counts.append(
            dict(
                arm=arm,
                seed=seed,
                steps=status["steps"],
                optimizer_updates=status["optimizer_updates"],
                elapsed=status["elapsed"],
                mean_kl=np.mean([v["kl"] for v in logs]),
            )
        )
    write(ROOT / "compute.csv", counts)


if __name__ == "__main__":
    main()
