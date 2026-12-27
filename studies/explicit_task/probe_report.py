"""Summarise own_probe.py: return by latent input, and estimation error / sample shape by history length."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TASKS = {190: "MetaFrozenLake", 189: "HiddenRoute", 191: "XLand", 178: "DarkPoint", 179: "DarkPointCorners", 192: "Room40", 194: "Navigation"}
f = lambda a: f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"
lines = ["# FM 자기 롤아웃 모델 진단", "", "학습 시드 42·43·44의 평균 ± 시드 표본 표준편차. 학습 없이 평가만 바꿨다.", ""]
for i, name in TASKS.items():
    if len(list((HERE / "probe").glob(f"E{i}-*-history-OOD.npz"))) < 3:
        continue
    lines += [f"## E{i} {name}", "", "### 정책에 넣는 z에 따른 누적 Return", "", "|분할|표본 1개 (학습과 같음)|표본 32개 평균|z = 0|평균 − 1개|0 − 1개|", "|---|---:|---:|---:|---:|---:|"]
    for sp in ("ID", "OOD"):
        r = {m: np.array([np.load(HERE / f"probe/E{i}-{s}-{m}-{sp}.npz")["reward"].sum(-1).mean() for s in (42, 43, 44)]) for m in ("one", "mean", "zero")}
        lines.append(f"|{sp}|{f(r['one'])}|{f(r['mean'])}|{f(r['zero'])}|{f(r['mean'] - r['one'])}|{f(r['zero'] - r['one'])}|")
    for sp in ("ID", "OOD"):
        d = [np.load(HERE / f"probe/E{i}-{s}-history-{sp}.npz") for s in (42, 43, 44)]
        k = d[0]["one"].shape[1]
        pick = sorted({0, 1, 2, 3, 5, k // 2, k - 1})
        lines += ["", f"### {sp}: 지난 회차 수에 따른 추정", "", "|지난 회차|이력 토큰|표본 1개 오차|표본 평균 오차|표본 표준편차|이봉 계수 (같은 공분산 Gaussian)|쌍봉 판정 비율 % (Gaussian)|평균의 공백 비 (Gaussian)|", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for e in pick:
            g = lambda a, fn=np.mean: f([fn(x[a][:, e]) for x in d])
            frac = lambda a: f([100 * (x[a][:, e] > 5 / 9).mean() for x in d])
            lines.append(f"|{e}|{np.mean([x['tokens'][:, e].mean() for x in d]):.0f}|{g('one')}|{g('mean')}|{g('spread')}|{g('bc')} ({g('gauss_bc')})|{frac('bc')} ({frac('gauss_bc')})|{g('hole', np.median)} ({g('gauss_hole', np.median)})|")
    lines.append("")
lines += ["## 읽는 법", "", "- 오차는 정답 과제 코드와의 차원 평균 제곱근 오차다. 지난 회차 0은 이력이 없는 상태, 즉 사전분포다.",
          "- 이봉 계수는 표본 64개를 제1 주축에 투영한 (왜도² + 1) / 첨도다. 5/9를 넘으면 쌍봉으로 본다. 괄호는 평균과 공분산이 같은 Gaussian 표본 64개의 값이다.",
          "- 평균의 공백 비는 표본 평균에서 가장 가까운 표본까지의 거리를 표본끼리의 최근접 거리 중앙값으로 나눈 값이다. 여러 봉우리 사이 빈 곳에 평균이 놓이면 Gaussian 기준보다 커진다.",
          "- 이력은 학생이 평가 세계에서 직접 굴린 것이다. 표본 수 64는 차원이 큰 과제(64차원)에서 모양 통계의 해상도가 낮다."]
(HERE / "probe_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[4:-5]))
