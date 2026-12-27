"""Vanilla on-policy RMA stage2 on native SafeDarkPoint.

Teacher is frozen. Collect full blind Student histories under the current
deterministic context adapter, label only with true E(c), aggregate and
regress the raw bounded z. No event bypass, new policy, or inherited Student
archive for gradients. The full causal history is retained for the ICRL task.
"""
import argparse,json,math
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes,from_bytes
import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import configure_paper_model
from run_crax_native_direct_z import Collector,load_teacher,key,score, evaluate
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.artifacts import atomic,durable_bytes,log,restored,sha

K,H=adapter.EPISODES,adapter.HORIZON
T=K*H


def load(path):return json.loads(Path(path).read_text())


def raw_statistics(d):
    # Inputs already use the fixed Teacher public-sensor scaling, and z is
    # tanh bounded. Identity post-scaling needs no old behavior archive or
    # learned moments from a tiny first rollout. This arm is raw-z RMA.
    return dict(norm=dict(mu=jnp.zeros(adapter.FRAME_SIZE),nu=jnp.ones(adapter.FRAME_SIZE)),
                z_mean=jnp.zeros(d),z_std=jnp.ones(d))


def unpack(path,tp,settings):
    with np.load(path,allow_pickle=False) as f:
        token,valid,budget,context,seeds=(f[k] for k in ("token","valid","budgets","task_context","native_seeds"))
    x,episode,seen=adapter.archive_frames(token,valid,budget,evidence=False)
    z=np.asarray(teacher.encode_context(tp,context,settings),np.float32)
    # All valid transitions, including cost-positive transitions, are kept.
    r=np.zeros((len(valid),K),np.float64);c=np.zeros_like(r);length=np.zeros((len(valid),K),np.int32)
    for i in range(len(valid)):
        idx=episode[i,valid[i]]
        r[i]=np.bincount(idx,weights=token[i,valid[i],26],minlength=K)
        c[i]=np.bincount(idx,weights=token[i,valid[i],27],minlength=K)
        length[i]=np.bincount(idx,minlength=K)
    return dict(x=x,valid=valid,z=z,seeds=seeds),score(r,c,length,budget)


def checkpoint(folder,params,opt_state,spectral,progress):
    name=f"learner-{progress['round']:04d}.msgpack";path=folder/name
    durable_bytes(path,to_bytes(dict(params=params,opt=opt_state,spectral=spectral)))
    old=progress.get("checkpoint")
    progress.update(checkpoint=name,checkpoint_sha256=sha(path))
    atomic(folder/"progress.json",progress)
    if old and old!=name:(folder/old).unlink(missing_ok=True)


def fit(args,tp,settings,digest):
    folder=args.run_dir
    cfg=dict(method="nominal",variant="online_RMA_phase2_raw_z",teacher_sha256=digest,
             seed=args.seed,target_steps=args.steps,target_updates=args.updates,worlds=args.worlds,
             batch=args.batch,minimum_buffer_maps=args.minimum_buffer_maps,lr=args.lr,
             history=dict(width=64,layers=4,heads=8,causal=True,across_episodes=True,
                          evidence_memory=False),
             normalization="fixed Teacher public sensor scaling, identity temporal and raw-z scale",
             checkpoint_selection="fixed final interaction and optimizer budget; no test selection",
             training="blind self-collected complete K20 Student trials; true E(c) labels only",
             inherited_teacher_steps=1501409,inherited_student_archive=False,
             teacher_parameters_frozen=True,separate_student_q=False,stochastic_motor=True,
             horizon=H,episodes=K,runner_sha256=sha(__file__),model_sha256=sha(adapter.__file__))
    path=folder/"config.json"
    if path.exists() and load(path)!=cfg:raise RuntimeError("Changed on-policy RMA recipe")
    atomic(path,cfg)
    if (folder/"fit.json").exists():
        f=load(folder/"fit.json")
        if sha(folder/"adapter.msgpack")!=f["adapter_sha256"]:raise RuntimeError("Changed RMA model")
        return
    # Same initial history/point-head architecture as deterministic offline RMA.
    params,spectral=adapter.initialize(key(args.seed,1),settings.code_size,"nominal")
    opt=adapter.optimizer(args.lr);opt_state=opt.init(params)
    stats=raw_statistics(settings.code_size)
    update=adapter.make_update("nominal",opt,args.attention)
    collector=Collector("nominal",16,settings,"step",True,False)
    replay=[];seen=set()
    progress=dict(round=0,steps=0,updates=0,maps=0,rounds=[],sampled_transitions=0,
                  sampled_tasks=0,collect_seconds=0.,learning_seconds=0.,session_seconds=0.)
    if (folder/"progress.json").exists():
        progress=load(folder/"progress.json")
        saved=folder/progress["checkpoint"]
        if sha(saved)!=progress["checkpoint_sha256"]:raise RuntimeError("Bad learner checkpoint")
        state=from_bytes(dict(params=params,opt=opt_state,spectral=spectral),saved.read_bytes())
        params,opt_state,spectral=state["params"],state["opt"],state["spectral"]
        for row in progress["rounds"]:
            p=folder/row["archive"]
            if sha(p)!=row["archive_sha256"]:raise RuntimeError("Bad RMA archive")
            d,_=unpack(p,tp,settings);replay.append(d);seen.update(map(int,d["seeds"]))
    else:checkpoint(folder,params,opt_state,spectral,progress)
    started=perf_counter();previous_seconds=progress["session_seconds"]
    try:
        while progress["steps"]<args.steps:
            i=progress["round"]
            p=folder/f"belief-data-{i+1:04d}.npz"
            begin=perf_counter()
            worlds=args.worlds
            if progress["rounds"]:
                previous=progress["rounds"][-1]
                remaining=args.steps-progress["steps"]
                worlds=max(1,min(worlds,math.ceil(remaining/(previous["steps"]/previous["maps"]))))
            if not p.exists():
                scenarios=collector.task.native_scenarios(np.random.default_rng([args.seed,73100,i]),worlds,"train")
                if set(map(int,scenarios[2]))&seen:raise RuntimeError("Duplicate training map seed")
                m=dict(params=params,spectral=spectral,stats=stats,prior=jnp.zeros((1,settings.code_size)))
                result=collector.collect(m,tp,scenarios,key(args.seed,41,i),record=True)
                archive=result[5]
                temp=p.with_suffix(".pending.npz")
                np.savez_compressed(temp,**archive);temp.replace(p)
            d,measured=unpack(p,tp,settings)
            if set(map(int,d["seeds"]))&seen:raise RuntimeError("Duplicate on-policy RMA map")
            seen.update(map(int,d["seeds"]));replay.append(d)
            count=int(d["valid"].sum())
            collect_time=perf_counter()-begin
            progress["steps"]+=count;progress["maps"]+=len(d["seeds"])
            progress["collect_seconds"]+=collect_time
            wanted=min(args.updates,int(args.updates*progress["steps"]/args.steps))
            if progress["maps"]<args.minimum_buffer_maps and progress["steps"]<args.steps:wanted=0
            if progress["steps"]>=args.steps:wanted=args.updates
            # Weight complete tasks uniformly, as in the shared-archive
            # nominal fit; within-task masks keep the full valid prefix.
            store={k:np.concatenate([x[k] for x in replay]) for k in ("x","valid","z")}
            losses=[];gn=[];begin=perf_counter()
            while progress["updates"]<wanted:
                j=progress["updates"]
                ids=np.random.default_rng([args.seed,88210,j]).integers(len(store["z"]),size=args.batch)
                params,opt_state,spectral,l,g=update(params,opt_state,spectral,stats["norm"],
                     store["x"][ids],store["valid"][ids],store["z"][ids],key(args.seed,45,j))
                lv,gv=float(l),float(g)
                if not np.isfinite(lv+gv):raise RuntimeError("Nonfinite on-policy RMA update")
                losses.append(lv);gn.append(gv)
                progress["updates"]+=1;progress["sampled_transitions"]+=int(store["valid"][ids].sum())
                progress["sampled_tasks"]+=len(ids)
            learning=perf_counter()-begin;progress["learning_seconds"]+=learning
            progress["round"]+=1
            row=dict(round=progress["round"],archive=p.name,archive_sha256=sha(p),steps=count,maps=len(d["seeds"]),
                cumulative_steps=progress["steps"],cumulative_updates=progress["updates"],loss=float(np.mean(losses)) if losses else None,
                gradient_norm=float(np.mean(gn)) if gn else None,collect_seconds=collect_time,learning_seconds=learning,
                **{k:measured[k] for k in ("trial_return","cost","violation","safe_success_rate","normalized_cost")})
            progress["rounds"].append(row);progress["session_seconds"]=previous_seconds+perf_counter()-started
            checkpoint(folder,params,opt_state,spectral,progress)
            log(folder,dict(stage="training",**row))
        model=dict(params=params,spectral=spectral,stats=stats,prior=jnp.zeros((1,settings.code_size)))
        durable_bytes(folder/"adapter.msgpack",to_bytes(model))
        total=progress["steps"];updates=progress["updates"]
        # Cost incurred during preparation is a metric, not an optimizer
        # target for vanilla RMA. No crash or contact samples are removed.
        total_cost=sum(r["cost"]*r["maps"]*K for r in progress["rounds"])
        violated=sum(r["violation"]*r["maps"]*K for r in progress["rounds"])
        fit=dict(completed=True,method="nominal",variant="online_RMA_phase2_raw_z",evidence_memory=False,
            teacher_sha256=digest,adapter_sha256=sha(folder/"adapter.msgpack"),
            new_simulator_steps=total,teacher_training_steps=1501409,total_logical_steps=1501409+total,
            fitted_tasks=progress["maps"],optimizer_updates=updates,supervised_token_presentations=progress["sampled_transitions"],
            sampled_tasks=progress["sampled_tasks"],sample_reuse=progress["sampled_transitions"]/total,
            collection_total_cost=total_cost,collection_violation_fraction=violated/(progress["maps"]*K),
            collect_seconds=progress["collect_seconds"],learning_seconds=progress["learning_seconds"],
            session_seconds=progress["session_seconds"],device=jax.devices()[0].device_kind,
            checkpoint_selection="final fixed budget")
        atomic(folder/"fit.json",fit);log(folder,dict(stage="fit_complete",**fit))
    finally:collector.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True);p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--eval-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=1001443)
    p.add_argument("--updates",type=int,default=1264)
    p.add_argument("--worlds",type=int,default=20)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--minimum-buffer-maps",type=int,default=64)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--attention",choices=("xla","cudnn"),default="xla")
    p.add_argument("--no-eval",action="store_true")
    args=p.parse_args();args.run_dir.mkdir(parents=True,exist_ok=True)
    if min(args.steps,args.updates,args.worlds,args.batch,args.minimum_buffer_maps)<1:raise ValueError("Positive RMA budgets required")
    jax.config.update("jax_default_matmul_precision","highest");configure_paper_model()
    tp,settings,digest=load_teacher(args.teacher)
    fit(args,tp,settings,digest)
    if args.no_eval:return
    from types import SimpleNamespace
    args.eval_dir.mkdir(parents=True,exist_ok=True)
    e=SimpleNamespace(run_dir=args.eval_dir,model_dir=args.run_dir,method="nominal",nfe=16,refresh="step",
            deterministic=False,eval_cohorts=["ID","OOD"],eval_seed=20265200,eval_worlds=64,eval_batch=32)
    evaluate(e,tp,settings,digest)
    f=load(args.run_dir/"fit.json")
    outputs={}
    for c in ("ID","OOD"):
        q=args.eval_dir/f"{c.lower()}_results.json";a=load(q)
        outputs[c]=dict(sha256=sha(q),**{k:a[k] for k in ("trial_return","cost","violation","safe_success_rate","seconds")})
    atomic(args.eval_dir/"completion.json",dict(completed=True,adapter_sha256=f["adapter_sha256"],job=dict(name="rma_online",seed=args.seed),outputs=outputs))


if __name__=="__main__":main()
