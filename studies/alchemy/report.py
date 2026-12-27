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
    result = ["|방법|ID 8|순서 OOD 8|ID 48|순서 OOD 48|Cost|위반율|", "|---|---:|---:|---:|---:|---|---|"]
    for i, j in items:
        a = cum[:, j, i].mean((0, -1))
        result.append(
            "|"
            + tag(i, j)
            + "|"
            + "|".join(f"{a[u, l]:.3f}" for l in range(2) for u in range(2))
            + "|해당 없음|해당 없음|"
        )
    return result


def wb(exp):
    job = "eval" if exp == "E11" else "diagnostic"
    lines = [
        "",
        "## W&B에서 비교하기",
        "",
        f"[로컬 프로젝트]({URL})에서 `config.experiment_id={exp}`, `job_type={job}`, `Tags contains alchemy`를 적용하고 `config.method`로 묶는다. 한 방법에 시드 42·43·44가 있다. 가로축은 `ID/episode` 또는 `OOD/episode`다.",
    ]
    lines += [
        (
            "세로축에 같은 분할의 `ppo_8_cumulative_return`, `bc_8_cumulative_return`을 놓는다. 48개는 8을 48로 바꾼다. 학습은 job_type=train, train/transitions 대비 train/return을 본다."
            if job == "eval"
            else "세로축에 같은 분할의 `ppo_48_cumulative_return`, `resolved_48_cumulative_return`, `fixed5_48_cumulative_return`을 놓는다. 전환 실험은 Gaussian과 FM에만 적용한다."
        ),
        "",
        "|방법|42|43|44|",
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
                    links.append(kind + " 검증 대기")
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
    "2026-12-17 KST · 통제 Symbolic Alchemy · 학습 42, 43, 44 · 평가 2026122011 · 초기 후보 8개와 48개 각각 ID와 순서 OOD에 48규칙 × 32반복 = 1,536과제씩 사용했다. K=10, H=2로 물약 한 번과 제출 한 번이다. 최대 누적 Return은 150점이다. 비용과 예산이 없으므로 단일·누적 Cost와 위반율은 모두 해당 없음이다. 성공은 해당 회차의 보상 15점이다.",
    "",
    "매회 돌과 물약을 교체하고 공개 관측으로 갱신한 가설 집합은 유지한다. 분할별로 같은 규칙과 물리 전이를 사용했다. ID는 축을 섞어 제시하고 OOD는 같은 빈도로 축을 묶어서 제시한다. 새로운 물리 규칙에 대한 일반화는 평가하지 않았다. 8개 조건은 물약과 축의 대응이 알려져 있고 부호가 불명확하다. 48개 조건에서는 대응도 불명확하다.",
    "",
    "Full은 전체 규칙을 인코딩하고 Axis는 현재 부족한 축에 해당하는 열만 인코딩한다. 두 Teacher 모두 각 시드에서 144/144 최적 행동을 맞혔다. 32차원 코드와 가설 집합을 사용해 각 추정기를 4,000회 학습했다. 정책은 16개 표본에 attention을 적용한다. 점추정기는 같은 출력을 반복한다. 2,048회 모방학습 중 검증 KL이 가장 낮은 정책을 골라 PPO 200회로 학습했다. 조건당 정책 선택 1,024,000회, 제출 포함 2,048,000전이다.",
    "",
    "[사전 기준](../../../../research/protocols/20261217_alchemy.md) · [시드별 전 회차](curves.csv) · [검산 기록](verified.json) · [공식 환경 재생](native.json) · [설계 검토](../review/design.txt) · [결과 검토](../review/results.txt)",
    "",
]
pairhead = [
    "",
    "### 학습 시드별 순서 OOD 차이와 평균",
    "",
    "반복별로 규칙 48개와 학습 시드를 먼저 평균했다. 32개 순서·잡음 묶음을 짝지어 10,000회 재표집한 95% 구간이다. 학습 시드나 새 규칙 모집단에 대한 구간으로 해석할 수 없다.",
    "",
    "|대조|42|43|44|ID 평균|순서 OOD 평균 [구간]|",
    "|---|---:|---:|---:|---:|---:|",
]


def save(e, lines, items):
    lines += wb(e)
    for u, sp in enumerate(SPLITS):
        for l, b in enumerate(LEVELS):
            lines += [
                "",
                f"## {sp} · 초기 {b}개 · 회차별 적응",
                "",
                "|방법|k|Return|누적 Return|성공률|회차 전 평균 후보 수|현재 축 정답 확정률|Cost|위반율|",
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
                        f"|{tag(i, j)}|{k}|{v:.3f}|{total:.3f}|{success:.2f}%|{count:.3f}|{certain:.2f}%|해당 없음|해당 없음|"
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
        "지지"
        if ok
        else "현 조건에서 기각"
        if no or (cum[:, 0, 4, 0, 0] - cum[:, 0, 1, 0, 0]).mean() < -1
        else "유보"
    )
    items = [(i, j) for j in [0, 1] for i in range(6)]
    lines = (
        [
            "# E11 · 어떤 Teacher 코드가 Student에 유리한가",
            "",
            f"**주 비교 결과 · {verdict}**. 초기 8개 순서 OOD의 Gaussian에서 현재 축만 사용했을 때의 이득을 판정했다. 점추정기와 FM은 보조 비교다.",
        ]
        + base
        + ["## 10회 누적 Return", ""]
        + panel(items)
        + pairhead
        + [t[0] for t in tests]
    )
    lines += ["", "### 검증 KL 최솟값", "", "|방법|42|43|44|", "|---|---:|---:|---:|"]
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
        "### 미확정 판단과 행동 · 사후 분석",
        "",
        "정답 확정은 행동 전 남은 가설 모두가 현재 축의 정답 색에 동의하는 경우다. 후보 감소는 행동 후 전체 규칙 집합이 작아진 경우다. 비율은 각 분할·조건의 모든 시드·과제·회차를 합쳐 계산했다. 방법별 방문 이력과 분모가 다르므로 인과 효과로 해석할 수 없다.",
        "",
        "|분할|초기 후보|방법|미확정 회차 수|미확정 시 후보 감소율|확정 시 성공률|10회차 전 정답 확정률|",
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
        contrast(f"Full F→G 확정 전환 − {NAMES[i]} · 48", cum[:, 3, 2, :, 1] - cum[:, 0, i, :, 1])
        for i in [1, 2, 0]
    ]
    verdict = (
        "지지"
        if all(t[1] for t in tests[:2])
        else "현 조건에서 기각"
        if any(t[2] for t in tests[:2])
        else "유보"
    )
    lines = (
        [
            "# E12 · FM과 Gaussian을 언제 바꿀 것인가",
            "",
            f"**주 비교 결과 · {verdict}**. Full, 초기 48개에서 현재 축이 미확정이면 FM, 확정이면 Gaussian을 썼을 때 두 고정 정책보다 각각 1점 이상 나아지는지 측정했다.",
        ]
        + base
        + [
            "## 표 읽는 법",
            "",
            "- ppo는 원래 정책이다. fixed5는 1–5회에 행 이름의 추정기와 정책을 쓰고 6–10회는 상대 방법으로 둘 다 교체한다. swap5는 같은 시점에 추정기만 교체한다.",
            "- resolved는 현재 축의 정답 색이 확정되기 전에는 행 이름의 방법을, 확정된 경우 상대 방법을 쓴다. 매회 축에 따라 다시 판단한다. full_fm · resolved가 주 실험이다.",
            "- resample은 과제 내에서 유지하는 잡음 묶음만 새로 뽑는다. exchange는 같은 축·회차에서 다른 규칙의 기본 정책이 만든 이력의 코드를 사용한다. 서로 다른 규칙으로 강제했으므로 무작위 독립 입력과 구분한다.",
            "- prior는 매회 초기 단서만 사용한다. oracle은 실제 규칙의 코드를 반복해 정책에 제공하는 진단이다. 정상 배포에서는 제공되지 않는다.",
            "",
            "## 10회 누적 Return",
            "",
        ]
        + panel(items)
        + pairhead
        + [t[0] for t in tests]
    )
    save("E12", lines, items)


primary()
switches()
