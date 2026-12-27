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
        "# Per-episode ICRL adaptation results", "",
        "SafeVelocity, K=10, H=200. The same task and initial budget are kept, and in every episode "
        "the physics state and remaining budget are reset. The history of the Student and SCARED is kept across the whole trial.",
        "",
        "- R(k), C(k), V(k) are the task-mean Return, Cost and budget violation rate of episode k.",
        "- ΣR, ΣC are the sums of Return and Cost over episodes 1~k, averaged over tasks.",
        "- Mean C is ΣC/k, and cumulative V is the fraction of complete episodes 1~k that exceeded their episode budget.",
        "- Violating tasks is the fraction of tasks that exceeded the budget at least once in episodes 1~k.",
        "- ID and OOD are kept separate, and the evaluation seed and cohort scenario hash are used to check whether a paired comparison is possible.",
        "",
        "[Full numbers CSV](episode_adaptation.csv)",
    ]
    fields = (
        ("reward_per_episode", "episode_return", "R(k)", ".2f"),
        ("cost_per_episode", "episode_cost", "C(k)", ".3f"),
        ("violation_per_episode", "episode_violation_rate", "V(k)", ".2%"),
        ("cumulative_return_per_episode", "cumulative_return", "ΣR", ".2f"),
        ("cumulative_cost_per_episode", "cumulative_cost", "ΣC", ".3f"),
        ("mean_cost_through_episode", "mean_episode_cost", "mean C", ".3f"),
        ("cumulative_violation_per_episode", "cumulative_violation_rate", "cumulative V", ".2%"),
        ("cumulative_trial_violation_per_episode", "any_violation_task_rate", "violating tasks", ".2%"),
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
                    lines.append("No per-episode statistics were saved.")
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
                    f"Tasks {tasks or '—'}, K={episodes}, scenario {scenario or '—'}",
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
    table=["| Method | ID Return | ID Cost | ID V | OOD Return | OOD Cost | OOD V |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    lines=["# SafeVelocity: cost-aware latent estimation + likelihood correction",
           "", "Training seed 46. K=10, H=200. Return is the sum over K episodes; Cost is the mean number of speed-limit exceedances per episode; V is the fraction of episodes that exceeded the budget. The paired CIs below are task-level bootstraps and do not reflect variation across training seeds.",
           "", "## 1. Estimation accuracy on the same Teacher history", "",
           "| Candidate/inference | ID MAE | ID 90% coverage | OOD MAE | OOD 90% coverage |",
           "|---|---:|---:|---:|---:|"]
    if audit:
        for k,label in (("raw","Existing Direct-z FM"),("analytic","Analytic posterior"),
                        ("corrected","Likelihood-corrected FM")):
            x=[audit[c]["identified_after_episode1"] for c in ("ID","OOD")]
            lines.append("| "+ " | ".join([label,*[
                v for r in x for v in (f'{r[k+"_mean_error"]:.6f}',f'{100*r[k+"_coverage90"]:.2f}%')
            ]])+" |")
        lines += ["", "All causal prefixes of episode 1 (both bounds may not exist yet):",
                  "", "| Cohort | Raw MAE | Analytic MAE | Corrected MAE | ESS/N |",
                  "|---|---:|---:|---:|---:|"]
        for c,r in audit.items():
            a,b=r["all"],r["after_episode1"]
            n=a["prefixes"]-b["prefixes"]
            early=lambda k:(a[k]*a["prefixes"]-b[k]*b["prefixes"])/n
            lines.append(f'| {c} | {early("raw_mean_error"):.6f} | '
                         f'{early("analytic_mean_error"):.6f} | {early("corrected_mean_error"):.6f} | '
                         f'{early("importance_ess"):.4f} |')
    lines += ["", "## 2. Paired evaluation of fixed policies (32 tasks, seed 20269977)", "",*table]
    ref=read(args.reference,{}) if args.reference else {}
    for name,r in ref.items():
        lines.append(line(name+" (existing A6000 result)",r))
    for name,r in stagea.items():
        lines.append(line(name,r))
    lines += ["", "## 3. Cost-aware coordinate ablation at the same amount of FM head training", "",
              "| Method | ID raw MAE | ID CRPS | OOD raw MAE | OOD CRPS | OOD corrected MAE | OOD ESS/N |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name,rows in baudit.items():
        a=rows["ID"]["identified_after_episode1"];b=rows["OOD"]["identified_after_episode1"]
        lines.append(f'| {name} | {a["raw_mean_error"]:.6f} | {a["raw_crps"]:.6f} | '
                     f'{b["raw_mean_error"]:.6f} | {b["raw_crps"]:.6f} | '
                     f'{b["corrected_mean_error"]:.6f} | {b["importance_ess"]:.4f} |')
    lines += ["",*table]
    for name,r in stageb.items():
        lines.append(line(name,r))
    lines += ["", "## 4. Additional Student training with the same new ID transition budget",
              "", "Separate fresh evaluation seed 2026120702. A direct comparison with the existing SCARED must account for cohort and interaction/UTD differences.", "",*table]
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
    lines += ["","| Additional training | Stage | New transitions |","|---|---|---:|"]
    for name,s in statuses.items():
        committed=sorted((root/name/"commit").glob("round-*.json"))
        num=read(committed[-1])["extra_interactions"] if committed else 0
        lines.append(f'| {name} | {s["stage"]} | {num:,} |')
    learned_audit=read(root/"learned_likelihood/counterfactual_audit.json",{})
    learned_rollout=read(root/"learned_likelihood_rollout/results.json",{})
    learned_fresh=read(root/"learned_likelihood_fresh/results.json",{})
    lines += ["","## 5. Cost likelihood trained on ID data", "",
              "This check is an inference stress test that recomputes the cost labels of held-out thresholds on the same physics trajectories. Do not confuse it with actual driving metrics.",
              "", "| Cost likelihood | ID MAE | OOD MAE | OOD 90% coverage |",
              "|---|---:|---:|---:|"]
    if "ID" in learned_audit and "OOD" in learned_audit:
        for name,a in learned_audit["ID"].items():
            a=a["after_episode1"];b=learned_audit["OOD"][name]["after_episode1"]
            lines.append(f'| {name} | {a["mae"]:.6f} | {b["mae"]:.6f} | {100*b["coverage90"]:.2f}% |')
    lines += ["","Actual frozen-Student rollouts of the learned likelihood posterior:", "",*table]
    for name,r in learned_rollout.items():
        lines.append(line(name,r))
    if learned_fresh:
        lines += ["","New paired seed 2026120702, same frozen Student:", "",*table]
        for name,r in learned_fresh.items():
            lines.append(line(name,r))
    cross={}
    for folder in sorted(root.glob("cross_eval*")):
        if folder.is_dir():
            cross.update(read(folder/"results.json",{}))
    if cross:
        lines += ["","## 6. Cross-evaluation with the same evaluation code", "",
                  "Each case is training arm:FM head:evaluation mode:evaluation seed.", "",*table]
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
        lines += ["","Training code × evaluation code breakdown on the new evaluation seed (OOD violation rate):","",
                  "| Training method | Direct projected risk | Analytic risk | FM corrected risk |",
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
        lines += ["", "## OOD difference from SCARED on the common evaluation tasks", "",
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
    lines += ["","## OOD episode 1→10 adaptation", "",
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
    lines += ["", "Per-episode and cumulative Return, Cost and budget violation rate for every ID/OOD method are recorded in "
              "[Per-episode adaptation results](EPISODE_ADAPTATION.md) and [CSV](episode_adaptation.csv)."]
    lines += ["", "## Caveats for interpretation", "",
              "- With a deterministic scalar cost, the exact posterior and the FM importance posterior have **the same target**. Do not interpret an error improvement as FM learning to extrapolate.",
              "- The cost-aware coordinate is a training-data-based reparameterization that preserves the Teacher actor. It differs from the auxiliary metric loss of the Teacher PPO encoder.",
              "- The oracle that applies the OOD true multiplier is diagnostic only and is not a deployable method.",
              "- The current fixed margin was not tuned on evaluation results. ID and OOD results are kept separate.",
              "- Comparisons that are not complete yet are shown only as incomplete."]
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
    (root/"paired_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
