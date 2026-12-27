"""Offline paired audit. Run from repository root with NumPy."""
import csv
import json
from pathlib import Path

import numpy as np

MATCH = Path("runs/darkpoint_decision/matched")
PAIR = Path("runs/darkpoint_progress_20261214/paired/seed_42")
STRICT = Path("runs/darkpoint_strict")
FILES = {"history": PAIR/"history", "h+FM": PAIR/"fm_sample",
         "z-FM": STRICT/"remote/seed_42/fm_sample", "z-Gaussian": STRICT/"seed_42/gaussian"}
NAMES = ("gaussian", "fm")
SEEDS = list(range(45, 50))


def metrics(r, c, b):
    assert np.isin(r, [0, 1]).all() and r.shape[-1] == 20
    v = c > b[..., None]
    before = (r.cumsum(-1) == 0).sum(-1)
    after = 20 - r.sum(-1) - before
    return np.stack([r.sum(-1), c.sum(-1), c.mean(-1), v.mean(-1)*100,
                     before, after, (before < 20)*100], axis=-1), v


def controlled():
    data = np.full((2, 2, 3, 5, 256, 20, 3), np.nan)
    with (MATCH/"trials.csv").open() as f:
        for row in csv.DictReader(f):
            if row["method"] not in NAMES:
                continue
            key = (("ID", "OOD").index(row["split"]), NAMES.index(row["method"]),
                   (1, 2, 4).index(int(row["modes"])), SEEDS.index(int(row["estimator_seed"])),
                   int(row["task"]), int(row["k"])-1)
            assert np.isnan(data[key]).all()
            data[key] = [float(row[x]) for x in ("return", "cost", "budget")]
    assert np.isfinite(data).all()
    assert (data[..., 2] == data[:, :1, :1, :1, :, :1, 2]).all()
    return data


def natural(split):
    hashes = set()
    for name, folder in FILES.items():
        log = json.loads((folder/"evaluation/027000600.json").read_text())
        assert (log["eval_seed"], log["episodes"], log["horizon"], log["history_retained"],
                log["worlds_per_cohort"]) == (2026121001, 20, 75, True, 32)
        block = log["cohorts"][split]
        hashes.add(block["scenario_sha256"])
        assert len(hashes) == 1
        x = block["by_trial"]
        yield name, tuple(np.array(x[key])[None] for key in ("episode_return", "episode_cost", "initial_budget"))


def table(name, r, c, b, lines):
    stats, v = metrics(r, c, b)
    means = np.stack([r.mean((0, 1)), c.mean((0, 1)), v.mean((0, 1))*100], axis=1)
    lines.extend(["", f"### {name}", "", "|k|R|C|위반 %|ΣR|ΣC|평균 C|누적 위반 %|", "|---:"*8+"|"])
    for k, (step, total) in enumerate(zip(means, means.cumsum(0)), 1):
        vals = [*step, *total[:2], total[1]/k, total[2]/k]
        lines.append(f"|{k}|"+"|".join(f"{x:.3f}" for x in vals)+"|")
    return "|"+name+"|"+"|".join(f"{x:.3f}" for x in stats.mean((0, 1)))+"|", stats


def intervals(label, x, rng):
    # Draw task indices only. All methods, levels, episodes and seeds stay paired.
    by_task = x.mean(0)
    weights = rng.multinomial(len(by_task), np.ones(len(by_task))/len(by_task), size=10000)
    lo, hi = np.quantile(weights @ by_task/len(by_task), [.025, .975], axis=0)
    cells = [f"{m:.3f} [{l:.3f}, {u:.3f}]" for m,l,u in zip(by_task.mean(0), lo, hi)]
    return "|"+label+"|"+"|".join(cells)+"|"


def main():
    rng = np.random.default_rng(20261214)
    doc = ["# DarkPoint 재분석", "",
           "K=20, H=75. 에피소드별 물리와 예산 초기화, 과제 내 증거 유지. 위반은 매회 C>B, 누적 위반은 k회까지 초과한 에피소드의 비율. Σ는 과제당 누적값의 평균.",
           "통제 실험은 고정 Teacher 하나, 추정기 45–49, 평가 2026121311, 분할별 256과제, 생존 마스크 유지. 일반 실험은 학습 42, 평가 2026121001, 분할별 32과제, history 유지. 두 실험의 OOD 정의가 다르다.",
           "전 실패 수는 첫 성공 이전의 실패 횟수이며 미도달 시 20이다. 후 실패 수는 첫 성공 이후 실패 횟수다. 둘의 합은 20−ΣR이다. 도달은 한 번 이상 성공한 과제 비율이다.",
           "구간은 추정기 시드를 먼저 평균하고 과제를 묶어 10,000회 재표집한 탐색적 95% 구간이다. 시드와 Teacher 변동 및 다중 비교는 포함하지 않았다. Δ는 FM−Gaussian이다. 위반과 도달 차이는 %p다."]
    for split, data in zip(("ID", "OOD"), controlled()):
        curves, gaps = [], []
        header = ["", "|방법|ΣR|ΣC|평균 C|위반 %|전 실패|후 실패|도달 %|", "|---|"+"---:|"*7]
        doc.extend(["", "## "+split+" 통제", *header])
        for i, level in enumerate([1, 2, 4]):
            pair = []
            for j, name in enumerate(NAMES):
                a = data[j, i]
                row, stats = table(f"M{level} {name}", a[..., 0], a[..., 1], a[..., 0, 2], curves)
                doc.append(row)
                pair.append(stats)
            gaps.append(pair[1]-pair[0])
        doc.extend(["", "|차이|ΣR|ΣC|평균 C|위반|전 실패|후 실패|도달|", "|---|"+"---:|"*7])
        for label, gap in zip(["Δ1","Δ2","Δ4","Δ2−Δ1","Δ4−Δ1","Δ2−Δ4"], gaps+[gaps[1]-gaps[0],gaps[2]-gaps[0],gaps[1]-gaps[2]]):
            doc.append(intervals(label, gap, rng))
        doc.extend(["", "## "+split+" 일반", *header])
        for name, args in natural(split):
            row, _ = table(name, *args, curves)
            doc.append(row)
        doc.extend(["", "## "+split+" 에피소드별 결과", *curves])
    Path("docs/icml2027_curves.md").write_text("\n".join(doc)+"\n")


if __name__ == "__main__":
    main()
