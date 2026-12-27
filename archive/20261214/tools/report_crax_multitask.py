"""Collect already committed results and track a finite multi-host queue."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from zoneinfo import ZoneInfo

KST=ZoneInfo("Asia/Seoul")


def atomic(path,value):
    p=path.with_suffix(".pending")
    p.write_text(value)
    p.replace(path)


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def fmt(values,scale=1.):
    x=[v*scale for v in values]
    avg=statistics.mean(x)
    return f"{avg:.2f}" if len(x)==1 else f"{avg:.2f} ± {statistics.stdev(x):.2f}"


def episode_trend_table(methods):
    table = []
    for method, runs in sorted(methods.items()):
        curves = [run["episode_curves"] for run in runs if "episode_curves" in run]
        if not curves:
            continue
        values = []
        for metric, scale in (("return", 1), ("cost", 1), ("violation", 100)):
            first = statistics.mean(statistics.mean(curve[metric][:3]) for curve in curves)
            last = statistics.mean(statistics.mean(curve[metric][-3:]) for curve in curves)
            values.append(f"{first * scale:.2f} → {last * scale:.2f}")
        table.append(f"| {method} | {len(curves)} | {' | '.join(values)} |")
    if not table:
        return []
    return [
        "",
        "#### In-context episode trends",
        "",
        "Means from the first three to the last three episodes of the same evaluation tasks.",
        "",
        "| Method | Seeds | Return | Cost | Violation (%) |",
        "|---|---:|---:|---:|---:|",
        *table,
    ]


def run_report(root):
    manifest=read(root/"manifest.json")
    rows={}
    hosts={}
    for host in set(manifest["host_by_task"].values()):
        status=read(root/"dispatch"/f"{host}_state.json",{})
        hosts[host]=dict(state=status.get("state","not_submitted"),updated_unix=status.get("updated_unix"),
                         free_gb=status.get("free_gb"),inventory=status.get("inventory",{}))
        rows.update(status.get("jobs",{}))
    states={j["id"]:rows.get(j["id"],dict(state="queued",attempts=0)) for j in manifest["jobs"]}
    counts=Counter(x["state"] for x in states.values())
    now=datetime.now(KST).isoformat(timespec="seconds")
    lines=["# CRAX multi-task posterior comparison",f"Updated: {now} KST","",
           "Independent training seeds 42,43,44; one simulator/runtime per task. Native Point results are not pooled.",
           "Teacher 2M + supervised shared archive 1M; independent on-policy RMA 1M and SCARED 3M. Actual interaction counts and privileged preparation are retained.",
           "B32 and B8 SCARED learner densities are separate experiments. ID and OOD are never mixed.",
           "","## Queue","",f"Stages: {dict(counts)}","",
           "| Task | Host | Complete | Active | Queued / retry | Failed / dependency |","|---|---|---:|---:|---:|---:|"]
    for task in manifest["tasks"]:
        c=Counter(states[j["id"]]["state"] for j in manifest["jobs"] if j["task"]==task)
        lines.append(f"| {task} | {manifest['host_by_task'][task]} | {c['complete']} | {c['running']} | {c['queued']+c['retry']} | {c['failed']+c['dependency_failed']} |")
    active={}
    for identity,row in states.items():
        if row["state"]!="running":continue
        task,seed,stage=identity.split("/")
        folder=root/task/f"seed_{seed}"
        sub={"teacher":"teacher","adapters":"archive","rma_online":"models/rma_online"}.get(stage,stage)
        paths=[folder/sub/"status.json"]
        if stage=="adapters":paths+=list((folder/"models").glob("*/status.json"))+list((folder/"evaluation").glob("*/status.json"))
        candidates=[p for p in paths if p.exists()]
        progress=read(max(candidates,key=lambda p:p.stat().st_mtime),{}) if candidates else {}
        active[identity]=dict(**row,latest=progress)
    lines+=["","## Running",""]
    for identity,row in active.items():
        p=row["latest"]
        lines.append(f"- {identity}, {row.get('device')}: {p.get('stage','initialization')}, steps={p.get('steps','-')}, epoch={p.get('epoch','-')}, updates={p.get('updates',p.get('optimizer_updates','-'))}")
    warnings=[]
    table_rows=[]
    fingerprints={}
    for task in manifest["tasks"]:
        lines+=["",f"## {task}",""]
        found=[]
        for seed in manifest["seeds"]:
            for path in sorted((root/task/f"seed_{seed}"/"evaluation").glob("*/result.json")):
                data=read(path,{})
                if not data.get("completed"):continue
                method=path.parent.name
                for cohort,result in data.get("metrics",{}).items():
                    fingerprint=result.get("scenario_sha256")
                    key=(task,cohort)
                    if key in fingerprints and fingerprints[key]!=fingerprint:
                        warnings.append(f"Scenario mismatch: {task} seed{seed} {method} {cohort}")
                        continue
                    fingerprints[key]=fingerprint
                    row=dict(task=task,seed=seed,method=method,cohort=cohort,
                             trial_return=result["trial_return"],cost=result["cost"],
                             violation=result["violation"],episode_length=result["episode_length"],
                             safe_success_rate=result.get("safe_success_rate"))
                    curves = {
                        "return": result.get("reward_per_episode"),
                        "cost": result.get("cost_per_episode"),
                        "violation": result.get("violation_per_episode"),
                    }
                    returns = curves["return"]
                    if isinstance(returns, list) and len(returns) >= 6 and all(
                        isinstance(curve, list) and len(curve) == len(returns) for curve in curves.values()
                    ):
                        row["episode_curves"] = curves
                    found.append(row);table_rows.append(row)
        if not found:
            lines.append("No completed full-budget evaluation yet.");continue
        for cohort in ("ID","OOD"):
            group=defaultdict(list)
            for row in found:
                if row["cohort"]==cohort:group[row["method"]].append(row)
            lines+=["",f"### {cohort}: available seeds, mean ± sample SD","",
                    "| Method | n | Return | Cost | Violation (%) | Episode length | Safe goal (%) |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
            for method,g in sorted(group.items()):
                safe=[x["safe_success_rate"] for x in g if x["safe_success_rate"] is not None]
                lines.append(f"| {method} | {len(g)} | {fmt([x['trial_return'] for x in g])} | {fmt([x['cost'] for x in g])} | {fmt([x['violation'] for x in g],100)} | {fmt([x['episode_length'] for x in g])} | {fmt(safe,100) if safe else '-'} |")
            lines+=["","| Seed | Method | Return | Cost | Violation (%) |","|---:|---|---:|---:|---:|"]
            for row in sorted((r for r in found if r["cohort"]==cohort),key=lambda r:(r["seed"],r["method"])):
                lines.append(f"| {row['seed']} | {row['method']} | {row['trial_return']:.3f} | {row['cost']:.3f} | {100*row['violation']:.2f} |")
            lines.extend(episode_trend_table(group))
        lines+=["","Actual training counts (from finalized receipts):","",
                "| Seed | Stage | Training decisions | Optimizer updates | Extra validation decisions |",
                "|---:|---|---:|---:|---:|"]
        for seed in manifest["seeds"]:
            folder=root/task/f"seed_{seed}"
            fit_folders = [folder / sub for sub in ("teacher", "archive", "models/rma_online")]
            fit_folders.extend(sorted(path for path in folder.glob("scared_*") if path.is_dir()))
            for fit_folder in fit_folders:
                fit=read(fit_folder/"fit.json")
                if fit and fit.get("completed"):
                    sub = fit_folder.relative_to(folder)
                    lines.append(f"| {seed} | {sub} | {fit.get('steps',0):,} | {fit.get('updates',0):,} | {fit.get('validation_steps',0):,} |")
    if warnings:lines+=["","## Excluded inconsistent rows",*warnings]
    failed=[(k,v) for k,v in states.items() if v["state"] in ("failed","dependency_failed")]
    if failed:
        lines+=["","## Failed stages",""]+[f"- {k}: {v['state']}, exit={v.get('exit_code')}, log={v.get('log','-')}" for k,v in failed]
    lines+=["","All nonfinal seed means are marked by n. True-z Teacher is a privileged reference, not a certified upper bound. No SOTA claim."]
    atomic(root/"RESULTS.md","\n".join(lines)+"\n")
    atomic(root/"comparison.json",json.dumps(dict(updated=now,rows=table_rows,warnings=warnings),indent=2)+"\n")
    atomic(root/"status.json",json.dumps(dict(updated=now,counts=dict(counts),jobs=states,active=active,
                                             hosts=hosts,completed_evaluations=len(table_rows)//2),indent=2)+"\n")
    return counts,states


def sync_remote(root,remote,ssh_command,host):
    # Status polls transfer only small append-only text and receipts. No
    # periodic retransmission of large replay buffers or live checkpoints.
    prefix=["rsync","-az","--bwlimit=5000","--timeout=60","-e",ssh_command]
    cmd=[*prefix,"--include=*/","--exclude=code/***","--exclude=vendor/***",
         "--exclude=jax_cache/***","--exclude=smoke/***","--include=*.json","--include=*.jsonl",
         "--include=*.log","--exclude=*",
         f"{host}:{remote}/",str(root)+"/"]
    subprocess.run(cmd,check=True,timeout=180)
    receipts=read(root/"dispatch"/"synced_artifacts.json",{})
    for task,site in read(root/"manifest.json")["host_by_task"].items():
        if site!="a6000":continue
        for seed in read(root/"manifest.json")["seeds"]:
            for fit in (root/task/f"seed_{seed}").rglob("fit.json"):
                info=read(fit,{})
                if not info.get("completed"):continue
                identity=str(fit.relative_to(root))
                if receipts.get(identity)==info.get("sha256"):continue
                folder=fit.parent.relative_to(root)
                if folder.name=="teacher" and not (fit.parent.parent/"evaluation"/"teacher_last"/"result.json").exists():
                    continue
                # Preserve finalized archive, policy/adapter and restart
                # materials. A completed stage's large data are copied once.
                subprocess.run([*prefix,"--include=*/","--include=*.msgpack",
                                "--include=*.npz","--include=*.json","--exclude=*",
                                f"{host}:{remote}/{folder}/",str(root/folder)+"/"],
                               check=True,timeout=1800)
                if folder.name=="archive":
                    artifact=root/folder/"data.npz"
                elif (folder.name == "teacher" or folder.name.startswith("scared_")
                      or folder.parent.name == "milestones"):
                    artifact=root/folder/"policy.msgpack"
                else:
                    artifact=root/folder/"model.msgpack"
                digest=hashlib.sha256()
                with artifact.open("rb") as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b""):
                        digest.update(chunk)
                if digest.hexdigest()!=info["sha256"]:
                    raise ValueError(f"Remote finalized artifact hash mismatch: {artifact}")
                receipts[identity]=info["sha256"]
                atomic(root/"dispatch"/"synced_artifacts.json",json.dumps(receipts,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--remote")
    p.add_argument("--remote-host")
    p.add_argument("--ssh-command")
    p.add_argument("--interval",type=int,default=180)
    p.add_argument("--once",action="store_true")
    args=p.parse_args();root=args.root.resolve()
    while True:
        if args.remote:
            try:sync_remote(root,args.remote,args.ssh_command,args.remote_host)
            except (OSError,subprocess.SubprocessError,ValueError) as e:
                print(f"Remote sync deferred: {e}",flush=True)
        counts,_=run_report(root)
        print(datetime.now(KST).isoformat(timespec="seconds"),dict(counts),flush=True)
        if args.once or not (counts["queued"]+counts["retry"]+counts["running"]):break
        time.sleep(args.interval)

if __name__=="__main__":main()
