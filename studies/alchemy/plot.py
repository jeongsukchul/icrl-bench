"""Plot the E11 primary setting using the checked episode CSV."""

import csv
from check import ROOT, NAMES
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

folder = ROOT / "reports"
with (folder / "curves.csv").open() as f:
    rows = [x for x in csv.DictReader(f) if x["mode"] == "ppo" and x["initial"] == "8"]

plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c1ced3",
        "text.color": "#122e39",
        "xtick.color": "#374a58",
        "ytick.color": "#374a58",
    }
)
fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey="row")
series = ["#227f78", "#3060c1", "#c55524"]


def curve(n, sp, f):
    v = np.array([float(t[f]) for t in rows if t["split"] == sp and t["method"] == n])
    assert v.shape == (30,)
    return v.reshape(3, 10).mean(0)


for col, sp in enumerate(["ID", "OOD"]):
    axes[0, col].set_title(["ID", "Order OOD"][col], fontweight="bold", loc="left")
    for row, (field, label) in enumerate(
        [("reward", "Return per episode"), ("resolved_pct", "Optimal colour known (%)")]
    ):
        ax = axes[row, col]
        for i, n in enumerate(NAMES):
            ax.plot(
                range(1, 11),
                curve(n, sp, field),
                color=series[i % 3],
                ls="--" if i >= 3 else "-",
                lw=2.1,
                marker="o" if i < 3 else "s",
                ms=3.1,
                markerfacecolor="white" if i >= 3 else series[i % 3],
            )
        ax.set(xticks=range(1, 11), xlim=(0.85, 10.15), ylim=(-0.3, 15.8) if row == 0 else (-3, 105))
        ax.set_yticks([0, 5, 10, 15] if row == 0 else [0, 25, 50, 75, 100])
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", alpha=0.2)
        if col == 0:
            ax.set_ylabel(label)
        if row == 1:
            ax.set_xlabel("Episode")
fig.suptitle(
    "Alchemy   /   How quickly does the student identify the correct colour?",
    ha="left",
    x=0.067,
    y=0.972,
    fontsize=15,
    fontweight="bold",
)
fig.legend(
    handles=[Line2D([], [], color=c, lw=2.7, label=l) for c, l in zip(series, ["Point", "Gaussian", "FM"])]
    + [
        Line2D([], [], color="#233942", lw=2, marker=m, ms=4, ls=l, label=t)
        for m, l, t in [("o", "-", "Full rule"), ("s", "--", "Current axis only")]
    ],
    loc="upper left",
    bbox_to_anchor=(0.058, 0.925),
    frameon=False,
    ncol=5,
)
fig.subplots_adjust(top=0.797, bottom=0.15, left=0.089, right=0.97, hspace=0.21, wspace=0.13)
fig.text(
    0.064,
    0.03,
    "8 initial rules   /   3 training seeds   /   1,536 trials per split and seed   /   No cost or budget. Known means all remaining rules agree before acting.",
    fontsize=9,
    color="#435966",
)
fig.savefig(folder / "adaptation.png", dpi=145)
