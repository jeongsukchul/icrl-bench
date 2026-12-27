"""Report balanced DarkPoint decisions with fixed actor and paired task draws."""
import csv
import json
from pathlib import Path

import numpy as np

from icrl_bench.evaluation.controlled_stats import resolution

ROOT = Path("runs/darkpoint_decision")
FIELDS = ("return", "cost", "violation", "cumulative_return", "cumulative_cost",
          "mean_cost_through_k", "violation_through_k", "fraction_identified", "ambiguous_steps")


def report(root):
    cfg = json.loads((root / "config.json").read_text())["cfg"]
    arms = {"controls": ["exact8", "prior", "shuffled", "oracle"], "held/controls": ["exact_hold"]}
    arms.update({str(seed): ["point", "gaussian", "fm", "tilt"] for seed in cfg["seeds"]})
    with (root / "curves.csv").open("w") as cf, (root / "trials.csv").open("w") as tf:
        curves, trials = csv.writer(cf), csv.writer(tf)
        header = ["split", "method", "estimator_seed", "eval_seed", "modes"]
        curves.writerow(header + ["geometry", "tasks", "K", "H", "retain_history", "k", *FIELDS])
        trials.writerow(header + ["task", "angle_deg", "budget", "k", "return", "cost", "violation", "length"])
        for split in ("ID", "OOD"):
            ref, groups = {}, {}
            for run, names in arms.items():
                with np.load(root / run / f"drive_{split}.npz") as d:
                    for key in ("xy", "order", "budget", "seeds"):
                        np.testing.assert_array_equal(ref.setdefault(key, d[key]), d[key])
                    order, budget = d["order"], d["budget"]
                    flip = order[:, 0] ^ order[:, 1]
                    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
                    uv = signs[order[:, :2]] * d["xy"][:, None]
                    unit = uv / np.linalg.norm(uv, axis=-1, keepdims=True)
                    angle = np.degrees(np.arccos(np.clip((unit[:, 0]*unit[:, 1]).sum(-1), -1, 1)))
                    r, c, length, a = (d[k] for k in ("reward", "cost", "length", "ambiguous_steps"))
                    rem = resolution(d)
                    if run == "controls":
                        oracle = (r[-1], c[-1], length[-1])
                    for x, y in zip((r[-1], c[-1], length[-1]), oracle):
                        np.testing.assert_array_equal(x, y)
                    seed = run if run.isdigit() else "fixed"
                    for i, method in enumerate(names):
                        for j, m in enumerate((1, 2, 4)):
                            prefix = [split, method, seed, cfg["eval_seed"], m]
                            reward, cost = r[i, j], c[i, j]
                            exceed = cost > budget[:, None]
                            for t in range(len(cost)):
                                for k in range(cfg["episodes"]):
                                    trials.writerow([*prefix, t, angle[t] if m == 2 else "", budget[t], k+1,
                                                     reward[t,k], cost[t,k], int(exceed[t,k]), length[i,j,t,k]])
                            steps = np.arange(1, cfg["episodes"] + 1)
                            values = np.stack((reward, cost, exceed, reward.cumsum(1), cost.cumsum(1),
                                               cost.cumsum(1)/steps, exceed.cumsum(1)/steps,
                                               rem[i,j] == 1, a[i,j]), -1)
                            groups.setdefault((method,m), {})[seed] = values
            for (method, m), runs in groups.items():
                if len(runs) > 1:
                    runs["mean"] = np.mean(list(runs.values()), axis=0)
                for seed, values in runs.items():
                    masks = {"all": np.ones(len(flip), bool)}
                    if m == 2:
                        masks.update(opposite=flip == 3, adjacent=flip != 3)
                    for geom, mask in masks.items():
                        for k, row in enumerate(values[mask].mean(0), 1):
                            curves.writerow([split, method, seed, cfg["eval_seed"], m, geom, mask.sum(),
                                             cfg["episodes"], cfg["horizon"], True, k, *row])


if __name__ == "__main__":
    report(ROOT)
