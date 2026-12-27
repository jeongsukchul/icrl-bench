"""Generate the scientific figures and numeric tables for Experiment C."""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0bec5",
        "text.color": "#172f47",
        "axes.titlecolor": "#172f47",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "pdf.fonttype": 42,
    }
)
METHODS = {
    "point": ("Point", "#737883"),
    "gaussian": ("Gaussian", "#C05F0B"),
    "fm": ("FM", "#027870"),
    "tilt": ("FM + cost tilt", "#6B42AE"),
    "oracle": ("Oracle", "#20476B"),
    "exact_moment_gaussian": ("Exact moments", "#20476B"),
}


def rows(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def page(title, subtitle, cfg):
    fig = Figure(figsize=(11.7, 8.3))
    fig.text(
        0.06,
        0.942,
        "EXPERIMENT C     /     CRAX DARKPOINT                                     CONTROLLED MULTIMODALITY",
        weight="bold",
        color="#027870",
    )
    fig.text(0.06, 0.886, title, size=20, weight="bold")
    fig.text(0.06, 0.848, subtitle, size=10)
    fig.text(
        0.06,
        0.035,
        f"Estimator seeds {cfg['seeds']}     |     Evaluation seed {cfg['eval_seed']}     |     One frozen Teacher     |     Public candidate set and retained evidence across resets",
        size=8,
    )
    return fig


def plot(ax, x, y, name, title):
    label, color = METHODS[name]
    ax.plot(
        x,
        y,
        color=color,
        label=label,
        lw=1.8,
        linestyle="--" if name in ("oracle", "exact_moment_gaussian") else "-",
        marker="o" if len(x) == 3 else None,
    )
    ax.grid(axis="y", alpha=0.24)
    ax.set_title(title, pad=9)
    ax.set_xticks(x if len(x) == 3 else [1, 5, 10, 15, 20])
    ax.set_xlim(x[0] - 0.05, x[-1] + 0.05)
    ax.set_ylim(0, max(0.01, 1.07 * max(max(line.get_ydata()) for line in ax.lines)))
    ax.tick_params(length=0, pad=5)


def finish(pdf, fig, ax):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.052, 0.062),
        ncol=5,
        frameon=False,
    )
    pdf.savefig(fig)


def main(root):
    cfg = json.loads((root / "config.json").read_text())["cfg"]
    diag = rows(root, "diagnostics.csv")
    curves = rows(root, "curves.csv")
    modes = [1, 2, 4]
    ks = list(range(1, cfg["episodes"] + 1))
    avg = []
    keys = [
        "reward",
        "cost",
        "violation",
        "cumulative_reward",
        "cumulative_cost",
        "mean_cost",
        "episode_violation",
        "resolved",
        "ambiguous_fraction",
    ]
    for split in ("ID", "OOD"):
        for count in modes:
            for method in list(METHODS)[:5]:
                group = [
                    r for r in curves if (r["split"], int(r["modes"]), r["method"]) == (split, count, method)
                ]
                for k in ks:
                    matches = [r for r in group if int(r["k"]) == k]
                    assert sorted(int(r["seed"]) for r in matches) == sorted(cfg["seeds"])
                    avg.append(
                        dict(
                            split=split,
                            modes=count,
                            method=method,
                            k=k,
                            **{metric: np.mean([float(r[metric]) for r in matches]) for metric in keys},
                        )
                    )
    with (root / "means.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(avg[0]))
        w.writeheader()
        w.writerows(avg)
    with PdfPages(root / "experiment-c.pdf") as pdf:
        fig = page(
            "How well does each estimator recover the latent distribution?",
            f"{cfg['diagnostic_contexts']:,} queries per split. Horizontal axis shows possible goals. Exact moments uses privileged Gaussian parameters.",
            cfg,
        )
        axes = fig.subplots(2, 3)
        fig.subplots_adjust(left=0.09, right=0.96, bottom=0.19, top=0.76, wspace=0.33, hspace=0.55)
        for i, split in enumerate(("ID", "OOD")):
            for j, (key, title) in enumerate(
                [
                    ("energy_gap", "Energy gap  (lower is better)"),
                    ("coverage", "Mode coverage  (%)"),
                    ("tv", "Binned total variation"),
                ]
            ):
                for name in METHODS:
                    if name == "oracle":
                        continue
                    y = [
                        np.mean(
                            [
                                float(r[key])
                                for r in diag
                                if (r["split"], int(r["modes"]), r["method"]) == (split, m, name)
                            ]
                        )
                        for m in modes
                    ]
                    plot(
                        axes[i, j],
                        modes,
                        np.array(y) * (100 if key == "coverage" else 1),
                        name,
                        f"{split}   /   {title}",
                    )
        fig.text(
            0.06,
            0.128,
            "Coverage uses a radius of 25% of minimum centre separation. FM and tilt share proposals. Tilt changes selection weights only.",
        )
        finish(pdf, fig, axes[0, 0])
        for split in ("ID", "OOD"):
            for m in modes:
                group = [r for r in avg if r["split"] == split and r["modes"] == m]
                fig = page(
                    f"{split}    /    {m} possible goal{'s' if m > 1 else ''} at reset",
                    f"{cfg['tasks']} paired tasks. Episode k along the horizontal axis. K = {len(ks)}, horizon = {cfg['horizon']}. Each episode has its own budget test.",
                    cfg,
                )
                axes = fig.subplots(3, 3)
                fig.subplots_adjust(left=0.09, right=0.96, bottom=0.155, top=0.775, wspace=0.32, hspace=0.68)
                titles = [
                    "Return",
                    "Cost",
                    "Violation (%)",
                    "Cumulative return",
                    "Cumulative cost",
                    "Mean cost so far",
                    "Episode violations so far (%)",
                    "Single survivor by k (%)",
                    "Steps with ambiguity (%)",
                ]
                for ax, key, title in zip(axes.flat, keys, titles):
                    for method in list(METHODS)[:5]:
                        y = [r[key] for r in group if r["method"] == method]
                        plot(ax, ks, np.array(y) * (100 if "%" in title else 1), method, title)
                finish(pdf, fig, axes[0, 0])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
