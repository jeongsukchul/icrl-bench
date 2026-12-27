"""Compare estimator-averaged FM against paired seed-independent controls."""

import json
from pathlib import Path

import numpy as np

from icrl_bench.context.estimators.controlled import METHODS
from icrl_bench.evaluation.controlled import write_csv
from icrl_bench.evaluation.controlled_stats import intervals, resolution
from icrl_bench.pipelines.controlled import CONTROLS, LEVELS, design


def report(root):
    cfg = json.loads((root / "config.json").read_text())["cfg"]
    dest = root / "controls"
    curves, raw, comparisons = [], [], []
    for split in ("ID", "OOD"):
        xy, order, budgets, seeds = design(cfg, split, cfg["tasks"])
        stats = {}
        for seed in [None, *cfg["seeds"]]:
            with np.load((dest if seed is None else root / str(seed)) / f"drive_{split}.npz") as d:
                for k, v in zip(("xy", "order", "budget", "seeds"), (xy, order, budgets, seeds)):
                    np.testing.assert_array_equal(d[k], v)
                rem = resolution(d)
                if seed is None:
                    oracle = {key: d[key][-1] for key in ("reward", "cost", "length")}
                    for key in oracle:
                        for arm in (0, 1):
                            np.testing.assert_array_equal(d[key][arm, 0], oracle[key][0])
                else:
                    for key, value in oracle.items():
                        np.testing.assert_array_equal(d[key][-1], value)
                for i, name in enumerate(CONTROLS if seed is None else METHODS):
                    if seed is not None and name == "oracle":
                        continue
                    for j, level in enumerate(LEVELS):
                        r, c, lengths, a = [
                            d[key][i, j] for key in ("reward", "cost", "length", "ambiguous_steps")
                        ]
                        v = (c > budgets[:, None]).astype(float)
                        result = np.stack(
                            [
                                r,
                                c,
                                v,
                                r.cumsum(1),
                                c.cumsum(1),
                                c.cumsum(1) / np.arange(1, c.shape[1] + 1),
                                v.cumsum(1) / np.arange(1, c.shape[1] + 1),
                                rem[i, j] == 1,
                                a.cumsum(1),
                            ],
                            -1,
                        )
                        stats.setdefault((name, level), []).append(result)
                        for t in range(len(r)):
                            for k in range(r.shape[1]):
                                raw.append(
                                    dict(
                                        split=split,
                                        method=name,
                                        modes=level,
                                        estimator_seed=seed,
                                        eval_seed=cfg["eval_seed"],
                                        task=t,
                                        k=k + 1,
                                        reward=r[t, k],
                                        cost=c[t, k],
                                        budget=budgets[t],
                                        violation=int(v[t, k]),
                                        length=lengths[t, k],
                                        ambiguous_steps=a[t, k],
                                        survivors=rem[i, j, t, k],
                                    )
                                )
        names = (
            "reward",
            "cost",
            "violation",
            "cumulative_reward",
            "cumulative_cost",
            "mean_cost",
            "episode_violation",
            "public_singleton_fraction",
            "cumulative_ambiguous_steps",
        )
        avg = {key: np.mean(v, axis=0) for key, v in stats.items()}
        for (name, level), arr in avg.items():
            for k, row in enumerate(arr.mean(0)):
                curves.append(
                    dict(
                        split=split,
                        method=name,
                        modes=level,
                        k=k + 1,
                        tasks=len(arr),
                        eval_seed=cfg["eval_seed"],
                        K=cfg["episodes"],
                        H=cfg["horizon"],
                        history_retained=True,
                        **dict(zip(names, row)),
                    )
                )
            if level == 4:
                print(split, name, np.round(arr.mean(0)[-1, 3:], 4))
        for a, b in [
            ("exact", "prior"),
            ("exact", "shuffled"),
            ("exact", "fm"),
            ("fm", "gaussian"),
            ("fm", "prior"),
            ("oracle", "exact"),
        ]:
            for level in LEVELS:
                delta = avg[a, level][:, -1] - avg[b, level][:, -1]
                block = 2 if "shuffled" in (a, b) else 1
                delta = delta.reshape(-1, block, len(names)).mean(1)
                indices = np.random.default_rng(cfg["eval_seed"]).integers(
                    len(delta), size=(10000, len(delta))
                )
                for metric, (mean, lo, hi) in zip(names, intervals(delta, indices)):
                    comparisons.append(
                        dict(
                            split=split,
                            modes=level,
                            method=a,
                            baseline=b,
                            block=block,
                            metric=metric,
                            estimate=mean,
                            low95=lo,
                            high95=hi,
                        )
                    )
    for name, rows in [("curves", curves), ("trials", raw), ("paired", comparisons)]:
        write_csv(dest / (name + ".csv"), rows)


if __name__ == "__main__":
    report(Path("runs/experiment_c"))
