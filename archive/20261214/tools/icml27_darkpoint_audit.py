"""Offline paired audit. Run from repository root with NumPy."""
import csv
import json
from pathlib import Path

import numpy as np

MATCH = Path("runs/darkpoint_decision/matched")
PAIR = Path("runs/darkpoint_progress_20261214/paired/seed_42")
STRICT = Path("runs/darkpoint_strict")
FILES = {"history": PAIR/"history", "h+FM": PAIR/"fm_sample",
         "z-FM": STRICT/"remote/seed_42/fm_sample", "z-Gaussian": STRICT/"seed_42/gaussian"}
NAMES = ("gaussian", "fm")
SEEDS = list(range(45, 50))


def metrics(r, c, b):
    assert np.isin(r, [0, 1]).all() and r.shape[-1] == 20
    v = c > b[..., None]
    before = (r.cumsum(-1) == 0).sum(-1)
    after = 20 - r.sum(-1) - before
    return np.stack([r.sum(-1), c.sum(-1), c.mean(-1), v.mean(-1)*100,
                     before, after, (before < 20)*100], axis=-1), v


def controlled():
    data = np.full((2, 2, 3, 5, 256, 20, 3), np.nan)
    with (MATCH/"trials.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] not in NAMES:
                continue
            key = (("ID", "OOD").index(row["split"]), NAMES.index(row["method"]),
                   (1, 2, 4).index(int(row["modes"])), SEEDS.index(int(row["estimator_seed"])),
                   int(row["task"]), int(row["k"])-1)
            assert np.isnan(data[key]).all()
            data[key] = [float(row[x]) for x in ("return", "cost", "budget")]
    assert np.isfinite(data).all()
    assert (data[..., 2] == data[:, :1, :1, :1, :, :1, 2]).all()
    return data


def natural(split):
    hashes = set()
    for name, folder in FILES.items():
        log = json.loads((folder/"evaluation/027000600.json").read_text())
        assert (log["eval_seed"], log["episodes"], log["horizon"], log["history_retained"],
                log["worlds_per_cohort"]) == (2026121001, 20, 75, True, 32)
        block = log["cohorts"][split]
        hashes.add(block["scenario_sha256"])
        assert len(hashes) == 1
        x = block["by_trial"]
        yield name, tuple(np.array(x[key])[None] for key in ("episode_return", "episode_cost", "initial_budget"))


def table(name, r, c, b, lines):
    stats, v = metrics(r, c, b)
    means = np.stack([r.mean((0, 1)), c.mean((0, 1)), v.mean((0, 1))*100], axis=1)
    lines.extend(["", f"### {name}", "", "|k|R|C|violation %|ΣR|ΣC|mean C|cumulative violation %|", "|---:"*8+"|"])
    for k, (step, total) in enumerate(zip(means, means.cumsum(0)), 1):
        vals = [*step, *total[:2], total[1]/k, total[2]/k]
        lines.append(f"|{k}|"+"|".join(f"{x:.3f}" for x in vals)+"|")
    return "|"+name+"|"+"|".join(f"{x:.3f}" for x in stats.mean((0, 1)))+"|", stats


def intervals(label, x, rng):
    # Draw task indices only. All methods, levels, episodes and seeds stay paired.
    by_task = x.mean(0)
    weights = rng.multinomial(len(by_task), np.ones(len(by_task))/len(by_task), size=10000)
    lo, hi = np.quantile(weights @ by_task/len(by_task), [.025, .975], axis=0)
    cells = [f"{m:.3f} [{l:.3f}, {u:.3f}]" for m,l,u in zip(by_task.mean(0), lo, hi)]
    return "|"+label+"|"+"|".join(cells)+"|"


def main():
    rng = np.random.default_rng(20261214)
    doc = ["# DarkPoint reanalysis", "",
           "K=20, H=75. Physics and budget are reset every episode; evidence is kept within a task. A violation is C>B in an episode; cumulative violation is the fraction of episodes up to k that exceeded the budget. Σ is the mean of the per-task cumulative value.",
           "The controlled experiment uses one fixed Teacher, estimators 45–49, evaluation 2026121311, 256 tasks per split, and keeps the survival mask. The general experiment uses training 42, evaluation 2026121001, 32 tasks per split, and keeps history. The two experiments define OOD differently.",
           "Failures before is the number of failures before the first success, and is 20 if the goal is never reached. Failures after is the number of failures after the first success. Their sum is 20−ΣR. Reach is the fraction of tasks that succeeded at least once.",
           "Intervals are exploratory 95% intervals: estimator seeds are averaged first, then tasks are resampled as clusters 10,000 times. Seed and Teacher variation and multiple comparisons are not included. Δ is FM−Gaussian. Violation and reach differences are in percentage points."]
    for split, data in zip(("ID", "OOD"), controlled()):
        curves, gaps = [], []
        header = ["", "|Method|ΣR|ΣC|mean C|violation %|failures before|failures after|reach %|", "|---|"+"---:|"*7]
        doc.extend(["", "## "+split+" controlled", *header])
        for i, level in enumerate([1, 2, 4]):
            pair = []
            for j, name in enumerate(NAMES):
                a = data[j, i]
                row, stats = table(f"M{level} {name}", a[..., 0], a[..., 1], a[..., 0, 2], curves)
                doc.append(row)
                pair.append(stats)
            gaps.append(pair[1]-pair[0])
        doc.extend(["", "|Difference|ΣR|ΣC|mean C|violation|failures before|failures after|reach|", "|---|"+"---:|"*7])
        for label, gap in zip(["Δ1","Δ2","Δ4","Δ2−Δ1","Δ4−Δ1","Δ2−Δ4"], gaps+[gaps[1]-gaps[0],gaps[2]-gaps[0],gaps[1]-gaps[2]]):
            doc.append(intervals(label, gap, rng))
        doc.extend(["", "## "+split+" general", *header])
        for name, args in natural(split):
            row, _ = table(name, *args, curves)
            doc.append(row)
        doc.extend(["", "## "+split+" per-episode results", *curves])
    Path("docs/icml2027_curves.md").write_text("\n".join(doc)+"\n")


if __name__ == "__main__":
    main()
