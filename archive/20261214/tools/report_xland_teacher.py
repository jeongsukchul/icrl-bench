"""Task-matched uncertainty and K-reset diagnostics for the XLand teacher."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from icrl_bench.artifacts import sha


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(a, b, indices):
    # a,b shape seeds x tasks x episodes. Resample tasks or pairs, never episodes.
    d = (a - b).mean((0, 2))
    d = d.reshape(indices.shape[1], -1).mean(1)
    lo, hi = np.quantile(d[indices].mean(1), [0.025, 0.975])
    return dict(delta=d.mean(), low95=lo, high95=hi)


def report(root, update):
    out = root / f"eval-{update}"
    cfg = json.loads((out / "config.json").read_text())
    seeds = cfg["seeds"]
    for key, h in cfg["policies"].items():
        arm, seed = key.split("-")
        assert sha(root / arm / seed / f"policy-{update}.msgpack") == h
    comparisons, summary, curves, raw = [], [], [], []
    for split in ("ID", "OOD", "paired"):
        path = root / (split + ".npz")
        assert sha(path) == cfg["splits"][split]
        with np.load(path) as data:
            ids = data["ids"]
            present = (data["objects"] == data["goals"][:, None, 1:3]).all(-1).any(-1)
            if split == "paired":
                np.testing.assert_array_equal(data["goals"][::2], data["goals"][1::2])
                np.testing.assert_array_equal(data["objects"][::2], data["objects"][1::2])
        groups = {"all": np.ones(len(ids), bool), "present": present, "absent": ~present}
        if split == "paired":
            with np.load(root.parent / "xland_audit/same_goal/small-1m.npz") as audit:
                np.testing.assert_array_equal(audit["pairs"].ravel(), ids)
            with np.load(root.parent / "xland_audit/same_goal/small-1m_plans.npz") as probe:
                groups["prior_disjoint_best"] = probe["disjoint_best"].repeat(2)
                groups["other_pairs"] = ~groups["prior_disjoint_best"]
        logs = []
        for seed in seeds:
            with np.load(out / f"{split}-{seed}.npz") as d:
                logs.append(dict(d))
            np.testing.assert_array_equal(logs[0]["keys"], logs[-1]["keys"])
            if split == "paired":
                np.testing.assert_array_equal(logs[-1]["keys"][::2], logs[-1]["keys"][1::2])
                np.testing.assert_array_equal(logs[-1]["teacher_code"][::2], logs[-1]["swapped_code"][1::2])
        arms = [k.removesuffix("_return") for k in logs[0] if k.endswith("_return")]
        rewards = {a: np.stack([v[a + "_return"] for v in logs]).astype(float) for a in arms}
        for arm, r in rewards.items():
            assert r.shape == (len(seeds), len(ids), cfg["K"])
            for i, seed in enumerate(seeds):
                length = logs[i][arm + "_length"]
                np.testing.assert_allclose(r[i], (r[i] > 0) * (1 - 0.9 * length / cfg["horizon"]), atol=2e-6)
                for task_id, task in enumerate(ids):
                    for k, val in enumerate(r[i, task_id]):
                        raw.append(
                            dict(
                                split=split,
                                arm=arm,
                                seed=seed,
                                eval_seed=cfg["evaluation_seed"],
                                task=task,
                                k=k + 1,
                                reward=val,
                                success=int(val > 0),
                                length=length[task_id, k],
                                goal_present=int(present[task_id]),
                                cost="NA",
                                budget="NA",
                                violation="NA",
                            )
                        )
            for k in range(cfg["K"]):
                curves.append(
                    dict(
                        split=split,
                        arm=arm,
                        k=k + 1,
                        tasks=len(ids),
                        history_retained=False,
                        reward=r[:, :, k].mean(),
                        success=(r[:, :, k] > 0).mean(),
                        cumulative_reward=r[:, :, : k + 1].sum(2).mean(),
                        cumulative_successes=(r[:, :, : k + 1] > 0).sum(2).mean(),
                        cost="NA",
                        violation="NA",
                    )
                )
            for group, mask in groups.items():
                for seed, sub in [("mean", r[:, mask]), *zip(seeds, r[:, mask])]:
                    row = dict(
                        split=split,
                        group=group,
                        arm=arm,
                        seed=seed,
                        tasks=int(mask.sum()),
                        reward=sub.mean(),
                        success=(sub > 0).mean(),
                        cumulative_reward=sub.sum(-1).mean(),
                        cost="NA",
                        violation="NA",
                    )
                    summary.append(row)
                    if group == "all" and seed == "mean":
                        print(
                            split,
                            arm,
                            round(row["reward"], 4),
                            round(row["success"], 4),
                            round(row["cumulative_reward"], 3),
                        )
        for group, mask in groups.items():
            blocks = mask.sum() // (2 if split == "paired" else 1)
            indices = np.random.default_rng(cfg["evaluation_seed"]).integers(0, blocks, (10000, blocks))
            for arm in arms:
                if arm == "teacher":
                    continue
                a, b = rewards["teacher"][:, mask], rewards[arm][:, mask]
                for metric, aa, bb in [("return", a, b), ("success", 1.0 * (a > 0), 1.0 * (b > 0))]:
                    comparisons.append(
                        dict(
                            split=split,
                            group=group,
                            method="teacher",
                            baseline=arm,
                            metric=metric,
                            blocks=blocks,
                            **compare(aa, bb, indices),
                        )
                    )
    for name, rows in [
        ("summary", summary),
        ("trials", raw),
        ("curves", curves),
        ("paired_intervals", comparisons),
    ]:
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/xland_teacher"))
    p.add_argument("--update", type=int, default=920)
    args = p.parse_args()
    report(args.root, args.update)
