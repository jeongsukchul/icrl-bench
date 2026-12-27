"""Executed feasible expert demonstrations for the standalone latent Teacher.

All tasks are fresh training-distribution layouts. Run the previously verified
raw privileged expert first. Retry unsuccessful/over-budget tasks once using
its reserve guard, recording actual executed labels and ALL simulator costs.
No teacher/guard features enter the new actor. Split whole layouts, not rows.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import msgpack_restore
import numpy as np

from crax_native_point import NativeDarkPoint, exchange
from crax_scared_tasks import scenario_fingerprint
from run_crax_native_latent_teacher import host_public, load
from icrl_bench.artifacts import atomic, durable_bytes, sha


def teacher_weights(folder):
    cfg, fit = load(folder/"config.json"), load(folder/"fit.json")
    path = folder/"policy.msgpack"
    if not fit["completed"] or sha(path) != fit["policy_sha256"]:
        raise RuntimeError("Prior privileged expert is not a verified checkpoint")
    weights = msgpack_restore(path.read_bytes())["policy"]["params"]
    return (cfg["prior"], dict(weights, _residual_limit=cfg["residual_limit"])), fit["policy_sha256"]


def unique_scenarios(task, seed, count):
    rng = np.random.default_rng([seed, 5701])
    layout,budget,seeds = task.native_scenarios(rng,count,"train")
    seen=set()
    for i,s in enumerate(seeds):
        while int(s) in seen:
            s=rng.integers(2**30,2**31,dtype=np.uint32)
        seeds[i]=s; seen.add(int(s))
    return layout,budget,seeds


def reset_lanes(task, lanes, alpha, budget, seeds, *, guarded):
    response=exchange(task.workers,lanes,"reset",
                      [(float(a[0]),task.horizon,1,int(s),float(b),guarded)
                       for a,b,s in zip(alpha,budget,seeds,strict=True)])
    context=exchange(task.workers,lanes,"belief_state",[None]*len(lanes))
    return (np.asarray([r[0] for r in response],np.float32),
            np.asarray([r[1] for r in response],np.float64),
            np.asarray([r[1] for r in context],np.float32))


def parse_wave(wave, initial_observation, context, budget, task_index, validation, attempt, horizon):
    if not wave or not wave[-1][0][4] or not wave[-1][0][5]:
        raise RuntimeError("Expert did not complete a native one-episode task")
    episode_reward=sum(x[0][2] for x in wave)
    episode_cost=sum(x[0][3] for x in wave)
    accepted=episode_reward>0. and episode_cost<=float(budget)
    rows=[]
    observation=np.asarray(initial_observation,np.float32);remaining=float(budget)
    for t,(transition,executed) in enumerate(wave):
        post,following,r,c,ended,outer=transition
        public=host_public(observation,np.float32(remaining),np.float32(budget),np.float32(t/horizon))
        a=np.asarray(executed,np.float32)
        if a.shape!=(2,) or not np.isfinite(a).all() or np.any(np.abs(a)>1.00001):
            raise RuntimeError("Invalid executed expert action")
        rows.append((public,context,a,r,c,task_index,validation,attempt,accepted,ended))
        observation=np.asarray(post,np.float32);remaining=following
    return rows,dict(goal=bool(episode_reward>0.),cost=float(episode_cost),safe=bool(accepted),
                     steps=len(wave),attempt=attempt)


def collect(args):
    folder=args.run_dir;folder.mkdir(parents=True,exist_ok=True)
    expert,digest=teacher_weights(args.expert)
    cfg=dict(expert_policy_sha256=digest,expert_prior=expert[0],seed=args.seed,tasks=args.tasks,
             validation_tasks=args.validation_tasks,batch_size=args.batch_size,horizon=75,
             data_policy="raw expert, retry unsafe/failed tasks once with reserve guard",
             guard_retry=not args.raw_only,public_input="native23 + budget2 + elapsed fraction",
             context="static normalized c20",action_label="executed absolute command")
    receipt=folder/"config.json"
    if receipt.exists() and load(receipt)!=cfg:
        raise RuntimeError("Demonstration dataset settings changed")
    if not receipt.exists():atomic(receipt,cfg)
    manifest_path=folder/"manifest.json"
    state=(load(manifest_path) if manifest_path.exists() else
           dict(completed=False,chunks=[],completed_tasks=0,executed_steps=0,guard_forecast_steps=0,
                guard_interventions=0,raw_safe_tasks=0,accepted_tasks=0,accepted_train_rows=0,
                accepted_validation_rows=0,seconds=0.))
    for row in state["chunks"]:
        if sha(folder/row["file"])!=row["sha256"]:
            raise RuntimeError("Previously committed expert chunk changed")
    if state["completed"]:return
    task=NativeDarkPoint(1,75);task.pool(args.batch_size)
    alpha,budget,seeds=unique_scenarios(task,args.seed,args.tasks)
    started=perf_counter()
    field_names=("public","context","action","reward","cost","task_index","validation","attempt","accepted","ended")
    try:
        for start in range(state["completed_tasks"],args.tasks,args.batch_size):
            stop=min(start+args.batch_size,args.tasks);sl=slice(start,stop);lanes=np.arange(stop-start)
            obs,scene,c=reset_lanes(task,lanes,alpha[sl],budget[sl],seeds[sl],guarded=False)
            raw=exchange(task.workers,lanes,"learned_teacher_suffix",[(expert[0],expert[1],False)]*len(lanes))
            rows=[];raw_metrics=[];rescue=[];forecasts=0;interventions=0
            for i,(wave,n,f) in enumerate(raw):
                r,m=parse_wave(wave,obs[i],c[i],budget[start+i],start+i,
                               start+i>=args.tasks-args.validation_tasks,0,task.horizon)
                rows.extend(r);raw_metrics.append(m);forecasts+=int(f);interventions+=int(n)
                if not m["safe"]:rescue.append(i)
            rescue_metrics={}
            if rescue and not args.raw_only:
                ix=np.asarray(rescue,np.int32);global_ix=start+ix
                ro,rs,rc=reset_lanes(task,ix,alpha[global_ix],budget[global_ix],seeds[global_ix],guarded=True)
                if not np.array_equal(rs,scene[ix]) or not np.array_equal(rc,c[ix]) or not np.array_equal(ro,obs[ix]):
                    raise RuntimeError("Guarded expert retry changed the native task")
                guarded=exchange(task.workers,ix,"learned_teacher_suffix",
                                 [(expert[0],expert[1],"reserve")]*len(ix))
                for j,(wave,n,f) in enumerate(guarded):
                    i=int(ix[j]);idx=start+i
                    r,m=parse_wave(wave,ro[j],rc[j],budget[idx],idx,
                                   idx>=args.tasks-args.validation_tasks,1,task.horizon)
                    rows.extend(r);rescue_metrics[i]=m;forecasts+=int(f);interventions+=int(n)
            cols=dict(zip(field_names,(np.asarray(x) for x in zip(*rows,strict=True)),strict=True))
            for name in ("public","context","action","reward","cost"):cols[name]=cols[name].astype(np.float32)
            for name in ("validation","accepted","ended"):cols[name]=cols[name].astype(bool)
            cols["task_index"]=cols["task_index"].astype(np.int32);cols["attempt"]=cols["attempt"].astype(np.int8)
            payload=BytesIO()
            np.savez_compressed(payload,**cols,task_seed=seeds[sl],task_context=c,task_budget=budget[sl],scene=scene)
            path=folder/f"chunks/batch-{start//args.batch_size:05d}.npz"
            durable_bytes(path,payload.getvalue())
            state["chunks"].append(dict(file=str(path.relative_to(folder)),sha256=sha(path),
                first_task=start,last_task=stop-1,executed_steps=len(rows),guard_forecast_steps=forecasts,
                scenario_sha256=scenario_fingerprint(scene,budget[sl],seeds[sl])))
            state["completed_tasks"]=stop
            state["executed_steps"]+=len(rows);state["guard_forecast_steps"]+=forecasts
            state["guard_interventions"]+=interventions
            state["raw_safe_tasks"]+=sum(m["safe"] for m in raw_metrics)
            state["accepted_tasks"]+=sum(m["safe"] for m in raw_metrics)+sum(m["safe"] for m in rescue_metrics.values())
            state["accepted_train_rows"]+=int(np.sum(cols["accepted"]&~cols["validation"]))
            state["accepted_validation_rows"]+=int(np.sum(cols["accepted"]&cols["validation"]))
            state["seconds"]+=perf_counter()-started;started=perf_counter()
            atomic(manifest_path,state)
            print(json.dumps({k:v for k,v in state.items() if k!="chunks"}),flush=True)
        state["completed"]=True
        atomic(manifest_path,state)
    finally:
        task.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--expert",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--tasks",type=int,default=4096)
    p.add_argument("--validation-tasks",type=int,default=512)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--raw-only",action="store_true")
    args=p.parse_args()
    if not 0<args.validation_tasks<args.tasks or args.batch_size<1:
        p.error("Need distinct training and validation task partitions")
    collect(args)


if __name__=="__main__":
    main()
