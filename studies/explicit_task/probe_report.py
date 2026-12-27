"""Summarise own_probe.py: return by latent input, and estimation error / sample shape by history length."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TASKS = {190: "MetaFrozenLake", 189: "HiddenRoute", 191: "XLand", 178: "DarkPoint", 179: "DarkPointCorners", 192: "Room40", 194: "Navigation"}
f = lambda a: f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"
lines = ["# FM self-rollout model diagnostics", "", "Mean ± seed sample standard deviation over training seeds 42·43·44. Only the evaluation was changed, without training.", ""]
for i, name in TASKS.items():
    if len(list((HERE / "probe").glob(f"E{i}-*-history-OOD.npz"))) < 3:
        continue
    lines += [f"## E{i} {name}", "", "### Cumulative Return by the z fed to the policy", "", "|Split|1 sample (same as training)|Mean of 32 samples|z = 0|Mean − 1 sample|0 − 1 sample|", "|---|---:|---:|---:|---:|---:|"]
    for sp in ("ID", "OOD"):
        r = {m: np.array([np.load(HERE / f"probe/E{i}-{s}-{m}-{sp}.npz")["reward"].sum(-1).mean() for s in (42, 43, 44)]) for m in ("one", "mean", "zero")}
        lines.append(f"|{sp}|{f(r['one'])}|{f(r['mean'])}|{f(r['zero'])}|{f(r['mean'] - r['one'])}|{f(r['zero'] - r['one'])}|")
    for sp in ("ID", "OOD"):
        d = [np.load(HERE / f"probe/E{i}-{s}-history-{sp}.npz") for s in (42, 43, 44)]
        k = d[0]["one"].shape[1]
        pick = sorted({0, 1, 2, 3, 5, k // 2, k - 1})
        lines += ["", f"### {sp}: estimation by number of past episodes", "", "|Past episodes|History tokens|1-sample error|Sample-mean error|Sample standard deviation|Bimodality coefficient (Gaussian with the same covariance)|Fraction judged bimodal % (Gaussian)|Gap ratio of the mean (Gaussian)|", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for e in pick:
            g = lambda a, fn=np.mean: f([fn(x[a][:, e]) for x in d])
            frac = lambda a: f([100 * (x[a][:, e] > 5 / 9).mean() for x in d])
            lines.append(f"|{e}|{np.mean([x['tokens'][:, e].mean() for x in d]):.0f}|{g('one')}|{g('mean')}|{g('spread')}|{g('bc')} ({g('gauss_bc')})|{frac('bc')} ({frac('gauss_bc')})|{g('hole', np.median)} ({g('gauss_hole', np.median)})|")
    lines.append("")
lines += ["## How to read", "", "- Error is the dimension-mean root squared error against the correct task code. Past episodes 0 is the state with no history, i.e. the prior.",
          "- The bimodality coefficient is (skewness² + 1) / kurtosis of the 64 samples projected onto the first principal axis. Above 5/9 it is regarded as bimodal. Parentheses give the value for 64 Gaussian samples with the same mean and covariance.",
          "- The gap ratio of the mean is the distance from the sample mean to the nearest sample divided by the median nearest-neighbor distance among samples. If the mean lies in an empty region between several modes, it is larger than the Gaussian baseline.",
          "- The history is what the Student rolled out itself in the evaluation worlds. With 64 samples, the resolution of shape statistics is low for high-dimensional tasks (64 dimensions)."]
(HERE / "probe_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[4:-5]))
