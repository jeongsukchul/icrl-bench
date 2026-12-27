"""Own-rollout arms against the recorded matched-label rows. Mean over training seeds 42-44, ± seed sample s.d."""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REC = HERE.parent / "icrl_bench_mirror/runs/track_a_1215/families_1218/reports"
TASKS = {190: "MetaFrozenLake", 189: "HiddenRoute", 191: "XLand", 177: "SymbolicAlchemy", 194: "Navigation",
         178: "DarkPoint", 179: "DarkPointCorners", 192: "Room40"}
OWN = ("ASTEROIDRe", "FMOwn", "PointOwn", "GaussianOwn", "GMM4Own", "VariBADOwn")
FIXED = {"FMOwn": "FM", "PointOwn": "Point", "GaussianOwn": "Gaussian", "GMM4Own": "GMM4"}
OLD = ("DPT", "ASTEROID", "FM", "Point", "Gaussian", "GMM4")


def recorded(i):
    rows = {}
    for sp, m, s, r, c in re.findall(r"^\|(ID|OOD)\|(\w+)\|(\d+)\|([-0-9.]+)\|([-0-9.—]+)\|", (REC / f"E{i}/seeds.md").read_text(), re.M):
        rows.setdefault((sp, m), {})[int(s)] = (float(r), float(c) if c != "—" else np.nan)
    return rows


def own(i):
    rows = {}
    for f in sorted((HERE / "raw").glob(f"E{i}-*.npz")):
        _, s, arm, sp = f.stem.split("-")
        with np.load(f) as d:
            rows.setdefault((sp, arm), {})[int(s)] = (float(d["reward"].sum(-1).mean()), float(d["cost"].mean()) if "cost" in d else np.nan)
    return rows


def cell(v):
    if not v:
        return "—"
    r = np.array([v[s][0] for s in sorted(v)])
    text = f"{r.mean():.3f} ± {r.std(ddof=1):.3f}" if len(r) == 3 else f"{r.mean():.3f} ({len(r)} seeds)"
    c = np.array([v[s][1] for s in sorted(v)])
    return text + (f" / cost {c.mean():.3f}" if np.isfinite(c).all() else "")


def main():
    lines = ["# ICRL-Bench action-label controlled bundle | latent methods trained on self-rollouts", "",
             "Cells are the mean ± seed sample standard deviation of cumulative Return over training seeds 42·43·44. For tasks with cost, the mean cost is also given. "
             "The recorded columns are values from the benchmark reports (E177~E194), and the Re and Own columns are values run this time with the same learner and evaluation worlds. "
             "ASTEROIDRe is the rerun control of the baseline. Own is the latent method trained on history collected by its own Student instead of fixed expert data.", ""]
    wins = []
    for i, name in TASKS.items():
        new, old = own(i), recorded(i)
        if not new:
            continue
        lines += [f"## E{i} {name}", "", "|Split|" + "|".join(f"{m} (recorded)" for m in OLD) + "|" + "|".join(OWN) + "|", "|---|" + "---:|" * (len(OLD) + len(OWN))]
        for sp in ("ID", "OOD"):
            lines.append(f"|{sp}|" + "|".join(cell(old.get((sp, m))) for m in OLD) + "|" + "|".join(cell(new.get((sp, m))) for m in OWN) + "|")
            base = new.get((sp, "ASTEROIDRe"), {})
            for m in OWN[1:]:
                v = new.get((sp, m), {})
                if len(v) == 3 and len(base) == 3:
                    d = np.array([v[s][0] - base[s][0] for s in (42, 43, 44)])
                    off = np.array([v[s][0] - old[(sp, FIXED[m])][s][0] for s in (42, 43, 44)]) if m in FIXED else None
                    dpt = np.array([v[s][0] - old[(sp, "DPT")][s][0] for s in (42, 43, 44)])
                    wins.append((name, sp, m, d, off, dpt))
        lines.append("")
    lines += ["## Same-seed differences", "", "|Task|Split|Method|− ASTEROIDRe|− fixed-data record of the same method|− DPT record|", "|---|---|---|---:|---:|---:|"]
    f = lambda d: "—" if d is None else f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} ({int((d > 0).sum())}/3)"
    lines += [f"|{n}|{sp}|{m}|{f(d)}|{f(o)}|{f(p)}|" for n, sp, m, d, o, p in wins]
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    main()
