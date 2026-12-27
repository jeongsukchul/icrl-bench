"""Summarize the likelihood study from committed results, never partial rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from crax_episode_metrics import episode_prefix_metrics


METRICS=("trial_return","cost","violation")


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def line(name,rows):
    def cell(c):
        if c not in rows:
            return ["—"]*3
        m=rows[c]["metrics"]
        return [f'{m["trial_return"]:.2f}',f'{m["cost"]:.4f}',f'{100*m["violation"]:.2f}%']
    return "| "+ " | ".join([name,*cell("ID"),*cell("OOD")])+" |"


def pairs(a,b,seed=46):
    if a["scenario_sha256"]!=b["scenario_sha256"]:
        raise ValueError("Cannot pair different task worlds")
    x=a["by_trial"];y=b["by_trial"];n=len(x["trial_return"])
    rng=np.random.default_rng(seed)
    ids=rng.integers(n,size=(10_000,n))
    out={}
    for k in METRICS:
        d=np.asarray(y[k])-np.asarray(x[k])
        out[k]={"mean":float(d.mean()),"ci95":np.quantile(d[ids].mean(1),[.025,.975]).tolist()}
    return out


def write_episode_report(root, groups):
    """Report episode and prefix metrics from the same completed task worlds."""
    lines = [
        "# Episode별 ICRL 적응 결과", "",
        "SafeVelocity, K=10, H=200. 동일 task와 초기 budget을 유지하며 매 episode에서 "
        "물리 상태와 남은 budget을 reset한다. Student와 SCARED의 history는 trial 전체에 걸쳐 유지된다.",
        "",
        "- R(k), C(k), V(k)는 k번째 episode의 task 평균 Return, Cost, budget 위반율이다.",
        "- ΣR, ΣC는 1~k번째 episode의 Return과 Cost 합을 task에 대해 평균한 값이다.",
        "- 평균 C는 ΣC/k이며, 누적 V는 1~k번째 완료 episode 중 각 episode의 budget을 초과한 비율이다.",
        "- 위반 task는 1~k번째 episode 중 적어도 한 번 budget을 초과한 task의 비율이다.",
        "- ID와 OOD를 분리하며, 같은 평가 seed와 cohort의 scenario hash로 paired 비교 가능 여부를 확인한다.",
        "",
        "[전체 수치 CSV](episode_adaptation.csv)",
    ]
    fields = (
        ("reward_per_episode", "episode_return", "R(k)", ".2f"),
        ("cost_per_episode", "episode_cost", "C(k)", ".3f"),
        ("violation_per_episode", "episode_violation_rate", "V(k)", ".2%"),
        ("cumulative_return_per_episode", "cumulative_return", "ΣR", ".2f"),
        ("cumulative_cost_per_episode", "cumulative_cost", "ΣC", ".3f"),
        ("mean_cost_through_episode", "mean_episode_cost", "평균 C", ".3f"),
        ("cumulative_violation_per_episode", "cumulative_violation_rate", "누적 V", ".2%"),
        ("cumulative_trial_violation_per_episode", "any_violation_task_rate", "위반 task", ".2%"),
    )
    records = []
    for group, seed, rows in groups:
        if not rows:
            continue
        lines += ["", f"## {group} (evaluation seed {seed})"]
        for name, cohorts in rows.items():
            for cohort in ("ID", "OOD"):
                if cohort not in cohorts:
                    continue
                metrics = cohorts[cohort]["metrics"]
                lines += ["", f"### {name} | {cohort}", ""]
                if any(key not in metrics for key, _, _, _ in fields[:3]):
                    lines.append("Episode별 통계가 저장되어 있지 않음.")
                    continue
                trials = metrics.get("by_trial", {})
                violations = None
                if "episode_cost" in trials and "initial_budget" in trials:
                    violations = np.asarray(trials["episode_cost"]) > np.asarray(trials["initial_budget"])[:, None]
                    np.testing.assert_allclose(violations.mean(axis=0), metrics["violation_per_episode"])
                data = {**metrics, **episode_prefix_metrics(metrics, violations=violations)}
                episodes = len(data["reward_per_episode"])
                tasks = len(trials.get("trial_return", [])) or len(metrics.get("scenarios", {}).get("budget", []))
                scenario = metrics.get("scenario_sha256", "")
                lines += [
                    f"Task 수 {tasks or '—'}, K={episodes}, scenario {scenario or '—'}",
                    "",
                    "| k | " + " | ".join(title for _, _, title, _ in fields) + " |",
                    "|---:" + "|---:" * len(fields) + "|",
                ]
                for k in range(episodes):
                    record = dict(source=group, method=name, evaluation_seed=seed, cohort=cohort,
                                  task_count=tasks or None, scenario_sha256=scenario, episode=k + 1)
                    cells = [str(k + 1)]
                    for key, column, _, fmt in fields:
                        value = data[key][k] if key in data else None
                        record[column] = value
                        cells.append(format(value, fmt) if value is not None else "—")
                    lines.append("| " + " | ".join(cells) + " |")
                    records.append(record)
    (root / "EPISODE_ADAPTATION.md").write_text("\n".join(lines) + "\n")
    with (root / "episode_adaptation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "source", "method", "evaluation_seed", "cohort", "task_count", "scenario_sha256", "episode",
            *(column for _, column, _, _ in fields),
        ])
        writer.writeheader()
        writer.writerows(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--reference",type=Path)
    args=p.parse_args()
    root=args.root
    stagea=read(root/"paired32/results.json",{})
    stageb=read(root/"metric_flow/results.json",{})
    audit=read(root/"paired32/posterior_audit.json",{})
    baudit=read(root/"metric_flow/posterior_audit.json",{})
    table=["| 방법 | ID Return | ID Cost | ID V | OOD Return | OOD Cost | OOD V |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    lines=["# SafeVelocity: cost-aware latent estimation + likelihood correction",
           "", "학습 시드 46. K=10, H=200. Return은 K개 episode 합; Cost는 episode당 평균 속도 초과 횟수; V는 budget 초과 episode 비율. 아래 paired CI는 task 단위 bootstrap으로 학습 시드 차이를 반영하지 않는다.",
           "", "## 1. 동일 Teacher history에서 추정 정확도", "",
           "| 후보/추론 | ID MAE | ID 90% coverage | OOD MAE | OOD 90% coverage |",
           "|---|---:|---:|---:|---:|"]
    if audit:
        for k,label in (("raw","기존 Direct-z FM"),("analytic","Analytic posterior"),
                        ("corrected","Likelihood-corrected FM")):
            x=[audit[c]["identified_after_episode1"] for c in ("ID","OOD")]
            lines.append("| "+ " | ".join([label,*[
                v for r in x for v in (f'{r[k+"_mean_error"]:.6f}',f'{100*r[k+"_coverage90"]:.2f}%')
            ]])+" |")
        lines += ["", "Episode 1의 모든 causal prefix (아직 양쪽 bound가 없을 수도 있음):",
                  "", "| Cohort | Raw MAE | Analytic MAE | Corrected MAE | ESS/N |",
                  "|---|---:|---:|---:|---:|"]
        for c,r in audit.items():
            a,b=r["all"],r["after_episode1"]
            n=a["prefixes"]-b["prefixes"]
            early=lambda k:(a[k]*a["prefixes"]-b[k]*b["prefixes"])/n
            lines.append(f'| {c} | {early("raw_mean_error"):.6f} | '
                         f'{early("analytic_mean_error"):.6f} | {early("corrected_mean_error"):.6f} | '
                         f'{early("importance_ess"):.4f} |')
    lines += ["", "## 2. 고정 policy의 paired 평가 (32 task, seed 20269977)", "",*table]
    ref=read(args.reference,{}) if args.reference else {}
    for name,r in ref.items():
        lines.append(line(name+" (기존 A6000 결과)",r))
    for name,r in stagea.items():
        lines.append(line(name,r))
    lines += ["", "## 3. 동일 FM head 학습량에서 cost-aware 좌표 ablation", "",
              "| 방법 | ID raw MAE | ID CRPS | OOD raw MAE | OOD CRPS | OOD corrected MAE | OOD ESS/N |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name,rows in baudit.items():
        a=rows["ID"]["identified_after_episode1"];b=rows["OOD"]["identified_after_episode1"]
        lines.append(f'| {name} | {a["raw_mean_error"]:.6f} | {a["raw_crps"]:.6f} | '
                     f'{b["raw_mean_error"]:.6f} | {b["raw_crps"]:.6f} | '
                     f'{b["corrected_mean_error"]:.6f} | {b["importance_ess"]:.4f} |')
    lines += ["",*table]
    for name,r in stageb.items():
        lines.append(line(name,r))
    lines += ["", "## 4. 동일한 새 ID transition 예산으로 Student 추가 학습",
              "", "별도 fresh 평가 seed 2026120702. 기존 SCARED와 직접 비교할 때는 cohort 및 interaction/UTD 차이를 고려해야 한다.", "",*table]
    continuation={}
    statuses={}
    for name in ("student_direct","student_cost_corrected","student_analytic"):
        folder=root/name
        statuses[name]=read(folder/"status.json",{"stage":"not_started"})
        a,b=read(folder/"initial.json"),read(folder/"final.json")
        if a:
            lines.append(line(name+" (initial)",a))
            continuation[name]={"initial":a}
        if b:
            lines.append(line(name+" (final)",b))
            continuation.setdefault(name,{})["final"]=b
    lines += ["","| 추가학습 | 단계 | 새 전이 |","|---|---|---:|"]
    for name,s in statuses.items():
        committed=sorted((root/name/"commit").glob("round-*.json"))
        num=read(committed[-1])["extra_interactions"] if committed else 0
        lines.append(f'| {name} | {s["stage"]} | {num:,} |')
    learned_audit=read(root/"learned_likelihood/counterfactual_audit.json",{})
    learned_rollout=read(root/"learned_likelihood_rollout/results.json",{})
    learned_fresh=read(root/"learned_likelihood_fresh/results.json",{})
    lines += ["","## 5. ID 데이터로 학습한 cost likelihood", "",
              "이 검사는 같은 물리 trajectory에서 held-out threshold의 cost label을 재계산한 inference stress test이다. 실제 주행 metric과 혼동하지 않는다.",
              "", "| Cost likelihood | ID MAE | OOD MAE | OOD 90% coverage |",
              "|---|---:|---:|---:|"]
    if "ID" in learned_audit and "OOD" in learned_audit:
        for name,a in learned_audit["ID"].items():
            a=a["after_episode1"];b=learned_audit["OOD"][name]["after_episode1"]
            lines.append(f'| {name} | {a["mae"]:.6f} | {b["mae"]:.6f} | {100*b["coverage90"]:.2f}% |')
    lines += ["","학습된 likelihood posterior의 실제 frozen Student rollout:", "",*table]
    for name,r in learned_rollout.items():
        lines.append(line(name,r))
    if learned_fresh:
        lines += ["","새 paired seed 2026120702, 같은 frozen Student:", "",*table]
        for name,r in learned_fresh.items():
            lines.append(line(name,r))
    cross={}
    for folder in sorted(root.glob("cross_eval*")):
        if folder.is_dir():
            cross.update(read(folder/"results.json",{}))
    if cross:
        lines += ["","## 6. 동일 evaluation code로 교차 평가", "",
                  "각 case는 학습 arm:FM head:평가 mode:평가 seed이다.", "",*table]
        for name,r in cross.items():
            lines.append(line(name,r))
    matrix={}
    for arm,r in continuation.items():
        if "final" not in r: continue
        name={"student_direct":"projected_risk",
              "student_cost_corrected":"corrected_risk",
              "student_analytic":"analytic_risk"}[arm]
        matrix.setdefault(arm,{})[name]=r["final"]
    for key,r in cross.items():
        arm,head,mode,seed=key.split(":")
        if seed=="2026120702" and "ID" in r and "OOD" in r:
            matrix.setdefault(arm,{})[mode]=r
    if matrix:
        lines += ["","새 평가 seed의 training code × evaluation code 분해 (OOD 위반율):","",
                  "| 학습 방법 | Direct projected risk | Analytic risk | FM corrected risk |",
                  "|---|---:|---:|---:|"]
        for name,row in matrix.items():
            values=[f'{100*row[m]["OOD"]["metrics"]["violation"]:.2f}%' if m in row else "—"
                    for m in ("projected_risk","analytic_risk","corrected_risk")]
            lines.append("| "+" | ".join([name,*values])+" |")
    summary={"posterior_audit":audit,"metric_audit":baudit,"student_status":statuses,
             "learned_likelihood_counterfactual":learned_audit,
             "cross_matrix":matrix,
             "paired_prior_reference":{},"continuation_change":{},"continuation_comparison":{},
             "matched_analytic_vs_corrected":{}}
    if "scared/1.00" in ref:
        a=ref["scared/1.00"]
        for name,r in {**stagea,**stageb,**{"learned/"+n:r for n,r in learned_rollout.items()}}.items():
            summary["paired_prior_reference"][name]={c:pairs(a[c]["metrics"],v["metrics"])
                for c,v in r.items() if c in a and a[c]["metrics"]["scenario_sha256"]==v["metrics"]["scenario_sha256"]}
        lines += ["", "## 공통 평가 task의 SCARED 대비 OOD 차이", "",
                  "| Method | Return Δ [95% CI] | Cost Δ [95% CI] | V Δ pp [95% CI] |",
                  "|---|---:|---:|---:|"]
        names=("student/analytic_risk","student/corrected_risk",
               "cost_metric/corrected_risk","learned/observed","learned/counterfactual_ID")
        for name in names:
            row=summary["paired_prior_reference"].get(name,{}).get("OOD")
            if not row: continue
            def format_ci(k,scale):
                x=row[k]
                return f'{scale*x["mean"]:+.2f} [{scale*x["ci95"][0]:+.2f}, {scale*x["ci95"][1]:+.2f}]'
            lines.append(f'| {name} | {format_ci("trial_return",1)} | {format_ci("cost",1)} | {format_ci("violation",100)} |')
    if "student/analytic_risk" in stagea and "student/corrected_risk" in stagea:
        for c in ("ID","OOD"):
            if c in stagea["student/analytic_risk"] and c in stagea["student/corrected_risk"]:
                summary["matched_analytic_vs_corrected"][c]=pairs(
                    stagea["student/analytic_risk"][c]["metrics"],
                    stagea["student/corrected_risk"][c]["metrics"])
    for name,r in continuation.items():
        if "initial" in r and "final" in r:
            summary["continuation_change"][name]={c:pairs(r["initial"][c]["metrics"],r["final"][c]["metrics"])
                                                   for c in ("ID","OOD")}
    if "student_direct" in continuation and "final" in continuation["student_direct"]:
        a=continuation["student_direct"]["final"]
        for name,r in continuation.items():
            if "final" in r:
                summary["continuation_comparison"][name]={c:pairs(a[c]["metrics"],r["final"][c]["metrics"])
                                                            for c in ("ID","OOD")}
    lines += ["","## OOD episode 1→10 적응", "",
              "| Method | Return 1→10 | Cost 1→10 | V 1→10 |",
              "|---|---:|---:|---:|"]
    curves={}
    for name in ("scared/1.00","student/raw","student/analytic_risk",
                 "student/corrected_risk","cost_metric/corrected_risk"):
        r=ref.get(name,stagea.get(name,stageb.get(name,{}))).get("OOD")
        if r: curves[name]=r["metrics"]
    for name,r in learned_rollout.items():
        if "OOD" in r: curves["learned/"+name]=r["OOD"]["metrics"]
    for name,r in continuation.items():
        if "final" in r: curves[name+" final"]=r["final"]["OOD"]["metrics"]
    for name,m in curves.items():
        r,c,v=m["reward_per_episode"],m["cost_per_episode"],m["violation_per_episode"]
        lines.append(f'| {name} | {r[0]:.2f}→{r[-1]:.2f} | {c[0]:.3f}→{c[-1]:.3f} | '
                     f'{100*v[0]:.2f}%→{100*v[-1]:.2f}% |')
    episode_groups = [
        ("SCARED reference", 20269977, ref),
        ("Fixed policy", read(root / "paired32/config.json", {}).get("seed", 20269977), stagea),
        ("Cost metric", read(root / "metric_flow/config.json", {}).get("eval_seed", 20269977), stageb),
        ("Learned likelihood", read(root / "learned_likelihood_rollout/config.json", {}).get("seed", 20269977),
         learned_rollout),
        ("Learned likelihood (fresh)", read(root / "learned_likelihood_fresh/config.json", {}).get("seed", 2026120702),
         learned_fresh),
    ]
    for name, rows in continuation.items():
        seed = read(root / name / "config.json", {}).get("eval_seed", 2026120702)
        episode_groups.append(("Student continuation " + name, seed, rows))
    for seed in sorted({name.rsplit(":", 1)[-1] for name in cross}):
        rows = {name: row for name, row in cross.items() if name.rsplit(":", 1)[-1] == seed}
        episode_groups.append(("Cross evaluation", seed, rows))
    write_episode_report(root, episode_groups)
    lines += ["", "모든 ID/OOD 방법의 에피소드별·누적 Return, Cost, budget 위반율은 "
              "[Episode별 적응 결과](EPISODE_ADAPTATION.md)와 [CSV](episode_adaptation.csv)에 기록했다."]
    lines += ["", "## 해석시 주의", "",
              "- 결정론적 scalar cost에서는 exact posterior와 FM importance posterior의 **target 자체가 동일**하다. 오차 개선을 FM의 외삽 학습으로 해석하지 않는다.",
              "- cost-aware 좌표는 Teacher actor를 보존하는 학습 데이터 기반 reparameterization이다. Teacher PPO encoder의 보조 metric loss와는 다르다.",
              "- OOD true multiplier를 적용한 oracle는 진단용이며 deployable method가 아니다.",
              "- 현재 고정 margin은 평가 결과로 조정하지 않았다. ID/OOD 결과를 분리한다.",
              "- 아직 완료되지 않은 비교는 미완료 상태만 표시한다."]
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
    (root/"paired_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
