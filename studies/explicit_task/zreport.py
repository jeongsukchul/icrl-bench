"""History-blind (Z), combined (VB) and shared-trunk (Joint) arms against the rerun ASTEROID control. Seeds 42-44."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TASKS = {190: "MetaFrozenLake", 189: "HiddenRoute", 191: "XLand", 177: "SymbolicAlchemy", 194: "Navigation",
         178: "DarkPoint", 179: "DarkPointCorners", 192: "Room40"}


def get(i, arm, sp):
    v = {}
    for s in (42, 43, 44):
        f = HERE / f"raw/E{i}-{s}-{arm}-{sp}.npz"
        if f.exists():
            with np.load(f) as d:
                v[s] = float(d["reward"].sum(-1).mean())
    return v


def main(arms):
    lines = ["|Task|Split|ASTEROIDRe|" + "|".join(arms) + "|", "|---|---|---:|" + "---:|" * len(arms)]
    for i, name in TASKS.items():
        for sp in ("ID", "OOD"):
            base = get(i, "ASTEROIDRe", sp)
            row = []
            for arm in arms:
                v = get(i, arm, sp)
                if len(v) < 3:
                    row.append(f"{len(v)} seeds" if v else "—")
                    continue
                r = np.array([v[s] for s in (42, 43, 44)])
                d = r - np.array([base[s] for s in (42, 43, 44)])
                row.append(f"{r.mean():.3f} ± {r.std(ddof=1):.3f} [{d.mean():+.3f}, {int((d > 0).sum())}/3]")
            if any(c != "—" for c in row):
                b = np.array(list(base.values()))
                lines.append(f"|{name}|{sp}|{b.mean():.3f} ± {b.std(ddof=1):.3f}|" + "|".join(row) + "|")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    main(sys.argv[1:])
