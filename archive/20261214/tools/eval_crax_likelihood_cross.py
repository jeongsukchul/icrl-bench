"""Cross training-code and evaluation-code factors for continuation checkpoints."""
import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp

import crax_multitask_posterior as m
import run_crax_multitask_posterior as run
import run_crax_fm_scared_ip as pilot
import eval_crax_likelihood_context as ev
from continue_crax_likelihood_student import load_head
from crax_native_point import configure_paper_model
from icrl_bench.artifacts import atomic, restored, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--decoder",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worlds",type=int,default=32)
    p.add_argument("--cases",nargs="+",required=True,
                   help="arm:head:mode:eval_seed")
    args=p.parse_args()
    if jax.default_backend()!="gpu" or jax.local_device_count()!=1:
        raise RuntimeError("One visible GPU required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    params,settings,_,inherited,w,b=ev.load_state(args)
    protocol=m.Protocol("halfcheetah",10,200)
    args.out.mkdir(parents=True,exist_ok=False)
    atomic(args.out/"config.json",dict(cases=args.cases,worlds=args.worlds,
                                      base_sha256=sha(args.checkpoint)))
    results={};collectors={};policies={"inherited":inherited};heads={}
    for case in args.cases:
        arm,head,mode,seed=case.split(":")
        seed=int(seed)
        if mode not in ("projected_risk","corrected_risk","analytic_risk"):
            raise ValueError("Unsupported cross condition")
        if arm not in policies:
            folder=args.study/arm
            cl=run.read(folder/"config.json")
            n=cl["rounds"]
            ck=folder/"checkpoint"/f"round-{n:03}.msgpack"
            receipt=run.read(folder/"commit"/f"round-{n:03}.json")
            if sha(ck)!=receipt["checkpoint_sha256"]:
                raise RuntimeError("Final continuation checkpoint receipt failed")
            policies[arm]=pilot.policy_for_rollout(restored(ck),True)
        if head not in heads:
            model,metric,stamp=load_head(args.study/"metric_flow"/head)
            heads[head]=(model,metric,stamp)
        model,metric,stamp=heads[head]
        pair=(head,mode)
        if pair not in collectors:
            collectors[pair]=ev.make_collector(protocol,settings,pilot.NFE,metric=metric,record=True,
                                    fixed_mode=ev.MODES.index(mode),fixed_teacher=False)
        collect=collectors[pair]
        results[case]={}
        for c in ("ID","OOD"):
            atomic(args.out/"status.json",dict(stage="evaluating",case=case,cohort=c))
            d,key=run.common_design(protocol,c,args.worlds,seed)
            t=perf_counter()
            events,diag,*_=collect(model,policies[arm],params,*d,key,w,b,
                                   jnp.int32(ev.MODES.index(mode)),jnp.asarray(False))
            jax.block_until_ready(events)
            result=dict(metrics=run.all_analysis(protocol,events,d),
                        diagnostics=ev.summarize_trace(diag,protocol),seconds=perf_counter()-t)
            results[case][c]=result
            atomic(args.out/"results.json",results)
            print(case,c,{k:result["metrics"][k] for k in ("trial_return","cost","violation")},flush=True)
    atomic(args.out/"status.json",dict(stage="complete",rows=sum(map(len,results.values()))))


if __name__=="__main__":
    main()
