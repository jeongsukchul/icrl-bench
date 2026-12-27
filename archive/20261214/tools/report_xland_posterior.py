"""Verify matched XLand trials and summarize complete K curves and paired comparisons."""

import csv
import json
from pathlib import Path

import numpy as np
from report_xland_teacher import compare, write

from icrl_bench.artifacts import sha
from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.inference.spec import XLAND_MATCHED, xland_metadata
from icrl_bench.tasks import XLAND

ROOT = Path("runs/xland_posterior")
TEACHER = Path("runs/xland_z64")
SEEDS = (42, 43, 44)
METHODS = ("det", "gaussian", "gmm", "fm")


def main(root=ROOT, methods=METHODS, seeds=SEEDS, joint=False, output=None, models=None):
    output = output or root
    models = models or {}
    output.mkdir(parents=True, exist_ok=True)

    def path_for(m, seed):
        return root / m / str(seed) if joint else root / str(seed) / m

    summary, curves, paired = [], [], []
    for seed in seeds:
        configs = [
            json.loads((path_for(models.get(m, m), seed) / "config.json").read_text()) for m in methods
        ]
        matched = joint and any(m in XLAND_MATCHED for m in methods)
        for name, cfg in zip(methods, configs, strict=True):
            label = cfg.pop("arm" if joint else "method")
            if matched:
                if (
                    name not in XLAND_MATCHED
                    or label != name
                    or cfg["seed"] != seed
                    or not cfg.get("encoder")
                ):
                    raise ValueError(f"Unexpected XLand treatment {name}, seed {seed}")
                expected = xland_metadata(name)
                for field in ("treatment", "nfe"):
                    if cfg.pop(field, None) != expected[field]:
                        raise ValueError(f"Wrong {field} for {name}")
                if cfg["particles"] != expected["particles"]:
                    raise ValueError(f"Wrong particle count for {name}")
            else:
                cfg.pop("encoder", None)
        if not all(c == configs[0] for c in configs):
            raise ValueError(f"Training conditions differ for seed {seed}")
    with (output / "trials.csv").open("w", newline="") as f:
        raw = csv.writer(f)
        raw.writerow(
            "split,task,method,seed,eval_seed,k,return,success,length,latent_mse,cost,budget,violation".split(
                ","
            )
        )
        for split in ("ID", "OOD"):
            ids = np.load(TEACHER / f"{split}.npz")["ids"]
            scores = {}
            for method in ["teacher", "goal", *methods, *[x + "_reset" for x in methods]]:
                rs = []
                ms = []
                for seed in seeds:
                    with np.load(TEACHER / "eval-920" / f"{split}-{seed}.npz") as t:
                        if method in ["teacher", "goal"]:
                            r = t[method + "_return"]
                            lengths = t[method + "_length"]
                            mse = np.full_like(r, np.nan)
                        else:
                            folder = path_for(method.removesuffix("_reset"), seed)
                            key = "reset" if method.endswith("_reset") else "history"
                            with np.load(folder / f"{split}.npz") as d:
                                assert str(d["model_sha"]) == sha(
                                    path_for(models.get(folder.parent.name, folder.parent.name), seed)
                                    / "model.msgpack"
                                    if joint
                                    else folder / "model.msgpack"
                                )
                                np.testing.assert_array_equal(d["keys"], t["keys"])
                                if method == methods[0] and seed == seeds[0]:
                                    noise = d["noise"]
                                np.testing.assert_array_equal(noise, d["noise"])
                                r = d[key + "_return"]
                                lengths = d[key + "_length"]
                                mse = np.full_like(r, np.nan) if joint else d[key + "_mse"]
                    assert r.shape == (len(ids), XLAND.episodes)
                    rs.append(r.astype(float))
                    ms.append(mse)
                    for i, task in enumerate(ids):
                        for j in range(XLAND.episodes):
                            raw.writerow(
                                (
                                    split,
                                    task,
                                    method,
                                    seed,
                                    2026121306,
                                    j + 1,
                                    r[i, j],
                                    int(r[i, j] > 0),
                                    lengths[i, j],
                                    mse[i, j] if np.isfinite(mse[i, j]) else "NA",
                                    "NA",
                                    "NA",
                                    "NA",
                                )
                            )
                r = np.stack(rs)
                mse = np.stack(ms)
                scores[method] = r
                for seed, arr, err in [
                    ("mean", r, mse),
                    *[(s, r[i : i + 1], mse[i : i + 1]) for i, s in enumerate(seeds)],
                ]:
                    info = dict(
                        split=split,
                        method=method,
                        seed=seed,
                        history=method in methods,
                        cost="NA",
                        violation="NA",
                        cumulative_cost="NA",
                        mean_cost_through_k="NA",
                        violation_through_k="NA",
                    )
                    summary.append(
                        dict(
                            **info,
                            reward=arr.mean(),
                            success=(arr > 0).mean(),
                            total=arr.sum(-1).mean(),
                            first5=arr[:, :, :5].mean(),
                            last5=arr[:, :, -5:].mean(),
                        )
                    )
                    curve = adaptation_curve(arr.reshape(-1, XLAND.episodes))
                    for j in range(XLAND.episodes):
                        p = arr[:, :, : j + 1]
                        curves.append(
                            dict(
                                **info,
                                k=j + 1,
                                reward=curve["reward_per_episode"][j],
                                success=(arr[:, :, j] > 0).mean(),
                                cumulative_reward=curve["cumulative_return_per_episode"][j],
                                success_through_k=(p > 0).mean(),
                                latent_mse=err[:, :, j].mean() if np.isfinite(err).all() else "NA",
                            )
                        )
            indices = np.random.default_rng(2026121309).integers(0, len(ids), (10000, len(ids)))
            for m in methods:
                for b in [m + "_reset", "teacher", "goal", *methods]:
                    if m == b:
                        continue
                    for metric, a, c in [
                        ("return_sum", scores[m], scores[b]),
                        ("success", scores[m] > 0, scores[b] > 0),
                    ]:
                        scale = XLAND.episodes if metric == "return_sum" else 1
                        paired.append(
                            dict(
                                split=split,
                                method=m,
                                baseline=b,
                                metric=metric,
                                **compare(scale * a, scale * c, indices),
                            )
                        )
    for name, rows in [("summary", summary), ("curves", curves), ("paired", paired)]:
        write(output / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
