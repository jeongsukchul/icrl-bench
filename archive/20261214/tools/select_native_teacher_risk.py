"""Feasibility-aware Teacher checkpoint selection on independent stochastic tasks.

Never choose a policy using canonical ID or OOD tests. The training runner's
default small-cohort selection is retained for provenance but not used here.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import run_crax_native_latent_teacher as runner
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, durable_bytes, restored, sha


def bootstrap(score, key=20263705):
    # Resample whole maps/trials, not highly correlated repeated episodes.
    n=score["trials"]
    idx=np.random.default_rng(key).integers(n,size=(20000,n))
    out={}
    for k in ("violation","safe_success","trial_return","cost"):
        x=np.asarray(score["by_trial"][k],np.float64)
        out[k]=np.percentile(x[idx].mean(1),[2.5,97.5]).tolist()
    return out


def select(rows, target, floor):
    good=[r for r in rows if r["violation"]<=target and r["goal_success_rate"]>=floor]
    feasible=[r for r in rows if r["violation"]<=target]
    competent=[r for r in rows if r["goal_success_rate"]>=floor]
    rank=lambda r:(r["safe_success_rate"],-r["violation"],r["goal_success_rate"])
    if good:return max(good,key=rank),"competent_and_feasible"
    if competent:return min(competent,key=lambda r:(r["violation"],-r["safe_success_rate"])),"competent_but_infeasible"
    if feasible:return max(feasible,key=rank),"feasible_but_not_competent"
    return max(rows,key=rank),"neither_criterion_met"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--validation-seed",type=int,default=20263705)
    p.add_argument("--validation-worlds",type=int,default=256)
    p.add_argument("--goal-floor",type=float,default=.85);p.add_argument("--violation-target",type=float,default=.05)
    p.add_argument("--eval-worlds",type=int,default=100);p.add_argument("--eval-batch",type=int,default=20)
    p.add_argument("--eval-episodes",type=int,default=20)
    p.add_argument("--confirmation-worlds",type=int,default=0)
    p.add_argument("--confirmation-seed",type=int,default=20264005)
    args=p.parse_args()
    if args.validation_seed in (runner.EVAL_SEED,runner.VALIDATION_SEED):
        p.error("Risk selection requires a distinct validation cohort")
    if min(args.validation_worlds,args.eval_worlds,args.eval_batch,args.eval_episodes)<1:
        p.error("Invalid evaluation dimensions")
    if args.confirmation_worlds:
        held=set(range(args.validation_seed,args.validation_seed+args.validation_worlds))
        canonical=set(range(runner.EVAL_SEED,runner.EVAL_SEED+args.eval_worlds))
        monitoring=set(range(runner.VALIDATION_SEED,runner.VALIDATION_SEED+64))
        confirmation=set(range(args.confirmation_seed,args.confirmation_seed+args.confirmation_worlds))
        if held&confirmation or canonical&confirmation or monitoring&confirmation:
            p.error("Fresh confirmation layouts overlap prior evaluation")
    args.output.mkdir(parents=True,exist_ok=True)
    fit=runner.load(args.source/"fit.json");history=runner.load(args.source/"training.json")
    cfg=runner.load(args.source/"config.json")
    if not fit["completed"] or sha(args.source/fit["checkpoint"])!=fit["checkpoint_sha256"]:
        raise RuntimeError("Risk selection requires a completed full learner checkpoint")
    settings=model.Settings(**cfg["learning"]["settings"])
    selection_protocol=dict(seed=args.validation_seed,worlds=args.validation_worlds,episodes=2,
        stochastic=True,violation_target=args.violation_target,goal_floor=args.goal_floor)
    choice_file=args.output/"selection.json"
    started=perf_counter()
    collector=runner.Collector(2,cfg["learning"]["horizon"],settings,public_reset=cfg["learning"]["public_reset"])
    rows=[];seen=set()
    try:
        for row in history["validation"]:
            digest=row["policy_sha256"]
            if digest in seen:continue
            seen.add(digest)
            policy=args.source/row["file"]
            if sha(policy)!=digest:raise RuntimeError("Risk validation policy digest mismatch")
            params=restored(policy)
            output=args.output/f"validation/policy-{row['round']:06d}-{digest[:16]}.json"
            s=runner.evaluate(collector,params,seed=args.validation_seed,cohort="ID",
                worlds=args.validation_worlds,batch=16,policy_hash=digest,stochastic=True,output=output)
            if rows and rows[0]["scenario_sha256"]!=s["scenario_sha256"]:
                raise RuntimeError("Risk checkpoint selection maps differ")
            item=dict(round=row["round"],steps=row["steps"],file=row["file"],policy_sha256=digest,
                **runner.select_metrics(s),scenario_sha256=s["scenario_sha256"],layout_bootstrap_95=bootstrap(s))
            rows.append(item)
            print("risk validation",item["steps"],item["goal_success_rate"],item["violation"],item["safe_success_rate"],flush=True)
            atomic(args.output/"selection_progress.json",dict(protocol=selection_protocol,candidates=rows))
    finally:collector.close()
    chosen,state=select(rows,args.violation_target,args.goal_floor)
    record=dict(protocol=selection_protocol,training_source=str(args.source.resolve()),selection_state=state,
                selected=chosen,candidates=rows)
    if choice_file.exists() and runner.load(choice_file)!=record:
        raise RuntimeError("Risk selection receipt changed")
    atomic(choice_file,record)
    paramfile=args.source/chosen["file"]
    durable_bytes(args.output/"policy.msgpack",paramfile.read_bytes())
    atomic(args.output/"config.json",cfg)
    atomic(args.output/"fit.json",dict(completed=True,total_steps=fit["total_steps"],best=chosen,
        policy_sha256=chosen["policy_sha256"],selection_only=True,source_training_checkpoint=fit["checkpoint_sha256"],
        device=fit["device"]))
    params=restored(args.output/"policy.msgpack")
    confirmation=None
    if args.confirmation_worlds:
        collector=runner.Collector(2,cfg["learning"]["horizon"],settings,public_reset=cfg["learning"]["public_reset"])
        try:
            s=runner.evaluate(collector,params,seed=args.confirmation_seed,cohort="ID",
                worlds=args.confirmation_worlds,batch=16,policy_hash=chosen["policy_sha256"],stochastic=True,
                output=args.output/"confirmation/id_results.json")
            confirmation=dict(s,layout_bootstrap_95=bootstrap(s))
            atomic(args.output/"confirmation/result.json",confirmation)
        finally:collector.close()
    scores={}
    for stochastic,label in ((False,"deterministic"),(True,"stochastic")):
        collector=runner.Collector(args.eval_episodes,cfg["learning"]["horizon"],settings,
            public_reset=cfg["learning"]["public_reset"])
        try:
            metrics={}
            for cohort in ("ID","OOD"):
                s=runner.evaluate(collector,params,seed=runner.EVAL_SEED,cohort=cohort,worlds=args.eval_worlds,
                    batch=args.eval_batch,policy_hash=chosen["policy_sha256"],stochastic=stochastic,
                    output=args.output/f"{label}/{cohort.lower()}.json")
                metrics[cohort]=dict(s,cost_per_step=s["cost"]/max(s["episode_length"],1.),layout_bootstrap_95=bootstrap(s))
            scores[label]=metrics
            atomic(args.output/f"{label}/result.json",dict(completed=True,metrics=metrics,policy_sha256=chosen["policy_sha256"]))
        finally:collector.close()
    atomic(args.output/"result.json",dict(completed=True,selection=record,metrics=scores,
        confirmation=confirmation,policy_sha256=chosen["policy_sha256"],total_training_steps=fit["total_steps"],
        seconds=perf_counter()-started))


if __name__=="__main__":
    main()
