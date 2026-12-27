"""Regenerate Alchemy decisions and episode curves from checked outputs."""

import csv
import json
import numpy as np
from check import ROOT, NAMES, MODES, SEEDS, LEVELS, sha

F = ROOT / "reports"
SPLITS = ["ID", "OOD"]
URL = "http://127.0.0.1:8080/sukchul/icrl-bench"
verified = json.loads((F / "verified.json").read_text())
assert json.loads((F / "native.json").read_text())["verified_trials"] == 17280
for s in SEEDS:
    assert sha(ROOT / "out" / str(s) / "eval.npz") == verified["seeds"][str(s)]["eval.npz"]


def stack(k):
    return np.stack([np.load(ROOT / "out" / str(s) / "eval.npz")[k] for s in SEEDS])


r = stack("reward")
before = stack("before")
after = stack("after")
known = stack("resolved").astype(bool)
cum = r.sum(-1).mean(-1)
w = np.random.default_rng(2026122011).multinomial(32, np.ones(32) / 32, 10000) / 32


def contrast(label, d):
    v = d.mean(-1)
    lo, hi = np.quantile(w @ d.mean(0).T, [0.025, 0.975], axis=0)
    text = (
        f"|{label}|"
        + "|".join(f"{n:+.3f}" for n in v[:, 1])
        + f"|{v[:, 0].mean():+.3f}|{v[:, 1].mean():+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]|"
    )
    return (
        text,
        bool(v[:, 1].mean() >= 1 and np.all(v[:, 1] > 0) and lo[1] > 0 and v[:, 0].mean() >= -1),
        bool(hi[1] < 1),
    )


def writecsv(path, rows):
    with path.open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def use(i, j):
    return i % 3 != 0 or j not in [2, 3, 4]


def tag(i, j):
    return NAMES[i] + " · " + MODES[j]


def panel(items):
    result = ["|Method|ID 8|Order OOD 8|ID 48|Order OOD 48|Cost|Violation rate|", "|---|---:|---:|---:|---:|---|---|"]
    for i, j in items:
        a = cum[:, j, i].mean((0, -1))
        result.append(
            "|"
            + tag(i, j)
            + "|"
            + "|".join(f"{a[u, l]:.3f}" for l in range(2) for u in range(2))
            + "|not applicable|not applicable|"
        )
    return result


def wb(exp):
    job = "eval" if exp == "E11" else "diagnostic"
    lines = [
        "",
        "## Comparing in W&B",
        "",
        f"In the [local project]({URL}), apply `config.experiment_id={exp}`, `job_type={job}`, `Tags contains alchemy` and group by `config.method`. Each method has seeds 42·43·44. The horizontal axis is `ID/episode` or `OOD/episode`.",
    ]
    lines += [
        (
            "Put `ppo_8_cumulative_return` and `bc_8_cumulative_return` of the same split on the vertical axis. For 48 candidates, change 8 to 48. For training, use job_type=train and look at train/return against train/transitions."
            if job == "eval"
            else "Put `ppo_48_cumulative_return`, `resolved_48_cumulative_return` and `fixed5_48_cumulative_return` of the same split on the vertical axis. The switching experiment applies only to Gaussian and FM."
        ),
        "",
        "|Method|42|43|44|",
        "|---|---|---|---|",
    ]
    for n in NAMES:
        entries = []
        for s in SEEDS:
            jobs = ["train", "eval"] if job == "eval" else [job]
            links = []
            for kind in jobs:
                name = f"alch1217{exp.lower()}{kind}{n.replace('_', '')}{s}"
                receipt = F / "wandb" / (name + ".json")
                if receipt.is_file():
                    v = json.loads(receipt.read_text())
                    assert v["length"] == (200 if kind == "train" else 10)
                    links.append(f"[{kind}]({v['url']})")
                else:
                    links.append(kind + " awaiting verification")
            entries.append(" · ".join(links))
        lines.append("|" + n + "|" + "|".join(entries) + "|")
    return lines


rows = []
for i, n in enumerate(NAMES):
    for j, mode in enumerate(MODES):
        if not use(i, j):
            continue
        for u, split in enumerate(SPLITS):
            for l, b in enumerate(LEVELS):
                for h, s in enumerate(SEEDS):
                    idx = (h, j, i, u, l)
                    a = r[idx]
                    for k in range(10):
                        rows.append(
                            dict(
                                method=n,
                                mode=mode,
                                split=split,
                                initial=b,
                                seed=s,
                                eval_seed=2026122011,
                                k=k + 1,
                                reward=a[..., k].mean(),
                                cumulative_return=a[..., : k + 1].sum(-1).mean(),
                                success_pct=100 * (a[..., k] == 15).mean(),
                                hypotheses_before=before[idx][..., k].mean(),
                                resolved_pct=100 * known[idx][..., k].mean(),
                                cost="NA",
                                budget="NA",
                                violation="NA",
                            )
                        )
writecsv(F / "curves.csv", rows)
base = [
    "",
    "2026-12-17 KST · Controlled Symbolic Alchemy · training 42, 43, 44 · evaluation 2026122011 · For 8 and 48 initial candidates, ID and order OOD each used 48 rules × 32 repetitions = 1,536 tasks. K=10, H=2, i.e. one potion and one submission. The maximum cumulative Return is 150 points. There is no cost or budget, so single and cumulative Cost and violation rate are all not applicable. Success is a reward of 15 points in that episode.",
    "",
    "Stones and potions are replaced every episode, and the hypothesis set updated from public observations is kept. The same rules and physical transitions were used per split. ID presents the axes shuffled and OOD presents the axes grouped at the same frequency. Generalization to new physical rules was not evaluated. In the 8-candidate condition, the potion-to-axis mapping is known and the sign is uncertain. In the 48-candidate condition, the mapping is also uncertain.",
    "",
    "Full encodes the whole rule and Axis encodes only the columns for the axis currently lacking. Both Teachers got 144/144 optimal actions right in each seed. Each estimator was trained for 4,000 updates using the 32-dimensional code and the hypothesis set. The policy applies attention to 16 samples. Point estimators repeat the same output. The policy with the lowest validation KL during 2,048 imitation updates was selected and trained with 200 PPO updates. Per condition this is 1,024,000 policy selections, or 2,048,000 transitions including submissions.",
    "",
    "[Pre-registered criteria](../../../../research/protocols/20261217_alchemy.md) · [All episodes per seed](curves.csv) · [Verification record](verified.json) · [Official environment replay](native.json) · [Design review](../review/design.txt) · [Result review](../review/results.txt)",
    "",
]
pairhead = [
    "",
    "### Order OOD differences per training seed and their mean",
    "",
    "For each repetition, the 48 rules and the training seeds were averaged first. This is a 95% interval from resampling the 32 order-and-noise bundles in pairs 10,000 times. It cannot be interpreted as an interval for the population of training seeds or new rules.",
    "",
    "|Contrast|42|43|44|ID mean|Order OOD mean [interval]|",
    "|---|---:|---:|---:|---:|---:|",
]


def save(e, lines, items):
    lines += wb(e)
    for u, sp in enumerate(SPLITS):
        for l, b in enumerate(LEVELS):
            lines += [
                "",
                f"## {sp} · {b} initial candidates · per-episode adaptation",
                "",
                "|Method|k|Return|Cumulative Return|Success rate|Mean candidates before the episode|Current-axis answer resolution rate|Cost|Violation rate|",
                "|---|---:|---:|---:|---:|---:|---:|---|---|",
            ]
            for i, j in items:
                idx = (slice(None), j, i, u, l)
                y = r[idx]
                vals = [
                    v.mean((0, 1, 2))
                    for v in (y, y.cumsum(-1), 100 * (y == 15), before[idx], 100 * known[idx])
                ]
                for k, (v, total, success, count, certain) in enumerate(zip(*vals), 1):
                    lines.append(
                        f"|{tag(i, j)}|{k}|{v:.3f}|{total:.3f}|{success:.2f}%|{count:.3f}|{certain:.2f}%|not applicable|not applicable|"
                    )
    out = F / f"{e}.md"
    out.write_text("\n".join(lines) + "\n")
    print(e, len(items), len(lines), lines[2])


def primary():
    tests = [
        contrast(
            f"Axis − Full · {NAMES[i].split('_')[1]} · {LEVELS[l]}",
            cum[:, 0, i + 3, :, l] - cum[:, 0, i, :, l],
        )
        for l in range(2)
        for i in (1, 2, 0)
    ]
    _, ok, no = tests[0]
    verdict = (
        "supported"
        if ok
        else "rejected under current conditions"
        if no or (cum[:, 0, 4, 0, 0] - cum[:, 0, 1, 0, 0]).mean() < -1
        else "on hold"
    )
    items = [(i, j) for j in [0, 1] for i in range(6)]
    lines = (
        [
            "# E11 · Which Teacher code benefits the Student",
            "",
            f"**Main comparison result · {verdict}**. The verdict was on the gain from using only the current axis with Gaussian on order OOD with 8 initial candidates. The point estimator and FM are auxiliary comparisons.",
        ]
        + base
        + ["## 10-episode cumulative Return", ""]
        + panel(items)
        + pairhead
        + [t[0] for t in tests]
    )
    lines += ["", "### Minimum validation KL", "", "|Method|42|43|44|", "|---|---:|---:|---:|"]
    kl = np.stack(
        [
            np.min([row["val"] for row in json.loads((ROOT / f"out/{s}/bc.json").read_text())], axis=0)
            for s in SEEDS
        ]
    )
    for i, n in enumerate(NAMES):
        lines.append("|" + n + "|" + "|".join("%.4f" % v for v in kl[:, i]) + "|")
    lines += [
        "",
        "### Unresolved judgments and actions · post-hoc analysis",
        "",
        "The answer is resolved when all hypotheses remaining before the action agree on the correct color of the current axis. Candidate reduction is when the whole rule set became smaller after the action. Ratios were computed by pooling all seeds, tasks and episodes of each split and condition. Visit histories and denominators differ by method, so they cannot be interpreted as causal effects.",
        "",
        "|Split|Initial candidates|Method|Unresolved episodes|Candidate reduction rate when unresolved|Success rate when resolved|Answer resolution rate before episode 10|",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for u, sp in enumerate(SPLITS):
        for l, b in enumerate(LEVELS):
            for i, n in enumerate(NAMES):
                idx = (slice(None), 0, i, u, l)
                h = known[idx]
                lines.append(
                    f"|{sp}|{b}|{n}|{(~h).sum()}|{100 * (after[idx] < before[idx])[~h].mean():.2f}%|{100 * (r[idx][h] == 15).mean():.2f}%|{100 * h[..., -1].mean():.2f}%|"
                )
    save("E11", lines, items)


def switches():
    items = [(i, j) for j in (0, 2, 3, 4, 5, 6, 7, 8) for i in range(6) if use(i, j)]
    tests = [
        contrast(f"Full F→G switch on resolution − {NAMES[i]} · 48", cum[:, 3, 2, :, 1] - cum[:, 0, i, :, 1])
        for i in [1, 2, 0]
    ]
    verdict = (
        "supported"
        if all(t[1] for t in tests[:2])
        else "rejected under current conditions"
        if any(t[2] for t in tests[:2])
        else "on hold"
    )
    lines = (
        [
            "# E12 · When to switch between FM and Gaussian",
            "",
            f"**Main comparison result · {verdict}**. With Full and 48 initial candidates, it measured whether using FM when the current axis is unresolved and Gaussian when resolved improves on each of the two fixed policies by at least 1 point.",
        ]
        + base
        + [
            "## How to read the tables",
            "",
            "- ppo is the original policy. fixed5 uses the estimator and policy named by the row for episodes 1–5 and replaces both with the other method for episodes 6–10. swap5 replaces only the estimator at the same point.",
            "- resolved uses the method named by the row before the correct color of the current axis is resolved, and the other method once it is resolved. It is re-decided every episode according to the axis. full_fm · resolved is the main experiment.",
            "- resample redraws only the noise bundle kept within the task. exchange uses the code of the history produced by the default policy of a different rule at the same axis and episode. Because it is forced to a different rule, it is distinguished from a random independent input.",
            "- prior uses only the initial cues every episode. oracle is a diagnostic that repeatedly provides the code of the true rule to the policy. It is not available in normal deployment.",
            "",
            "## 10-episode cumulative Return",
            "",
        ]
        + panel(items)
        + pairhead
        + [t[0] for t in tests]
    )
    save("E12", lines, items)


primary()
switches()
