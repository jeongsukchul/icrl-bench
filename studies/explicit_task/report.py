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
    text = f"{r.mean():.3f} ± {r.std(ddof=1):.3f}" if len(r) == 3 else f"{r.mean():.3f} (시드 {len(r)}개)"
    c = np.array([v[s][1] for s in sorted(v)])
    return text + (f" / 비용 {c.mean():.3f}" if np.isfinite(c).all() else "")


def main():
    lines = ["# ICRL-Bench 행동 라벨 통제 묶음 | latent 방법을 자기 롤아웃으로 학습", "",
             "셀은 누적 Return의 학습 시드 42·43·44 평균 ± 시드 표본 표준편차다. 비용이 있는 과제는 평균 비용을 함께 적었다. "
             "기록 열은 벤치마크 보고서(E177~E194)의 값이고, Re와 Own 열은 같은 학습기와 평가 세계로 이번에 돌린 값이다. "
             "ASTEROIDRe는 기준선의 재실행 대조다. Own은 latent 방법이 전문가 고정 자료 대신 자기 학생이 모은 이력으로 학습한 것이다.", ""]
    wins = []
    for i, name in TASKS.items():
        new, old = own(i), recorded(i)
        if not new:
            continue
        lines += [f"## E{i} {name}", "", "|분할|" + "|".join(f"{m} (기록)" for m in OLD) + "|" + "|".join(OWN) + "|", "|---|" + "---:|" * (len(OLD) + len(OWN))]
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
    lines += ["## 같은 시드의 차이", "", "|과제|분할|방법|− ASTEROIDRe|− 같은 방법의 고정 자료 기록|− DPT 기록|", "|---|---|---|---:|---:|---:|"]
    f = lambda d: "—" if d is None else f"{d.mean():+.3f} ± {d.std(ddof=1):.3f} ({int((d > 0).sum())}/3)"
    lines += [f"|{n}|{sp}|{m}|{f(d)}|{f(o)}|{f(p)}|" for n, sp, m, d, o, p in wins]
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    main()
