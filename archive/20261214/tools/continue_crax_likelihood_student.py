"""Matched SCARED continuation with the corrected latent used in rollout AND replay.

The Teacher and FM heads remain frozen. Every arm starts from the same
committed Student/optimizer, collects identical numbers of new ID task
trials, and uses its actually executed causal context in the replay batch.
This avoids fitting a Student on raw z and swapping the meaning of z only
at evaluation. Explicit oracle modes are not permitted for training.
"""
import argparse
from pathlib import Path
from time import perf_counter

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as m
import run_crax_multitask_posterior as run
import run_crax_fm_scared_ip as pilot
import eval_crax_likelihood_context as ev
from crax_native_point import configure_paper_model
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import learner as scared
from icrl_bench.artifacts import atomic, durable_bytes, restored, sha


TRAIN_STREAM=19512
TRAIN_MODES=("raw","projected_risk","analytic_risk","corrected_risk")


def load_head(folder):
    stamp=run.read(folder/"receipt.json")
    path=folder/"fm.msgpack"
    if sha(path)!=stamp["sha256"]:
        raise RuntimeError("FM head receipt failed")
    knots=stamp["coordinate"]
    metric=None if knots is None else (jnp.asarray(knots["grid"]),jnp.asarray(knots["cdf"]))
    return restored(path),metric,stamp


def record(events,frames,evidence,code,design,settings,protocol):
    rows={k:np.asarray(getattr(events,k)).swapaxes(0,1)
          for k in ("action","reward","cost","ended","trial_done","valid")}
    rows["frames"]=np.asarray(frames).swapaxes(0,1)
    rows["evidence"]=np.asarray(evidence).swapaxes(0,1)
    rows["context"]=np.concatenate((rows["frames"][...,:settings.public_size],
                                     np.asarray(code).swapaxes(0,1)),-1)
    rows["budget"]=np.asarray(design[1])
    if not rows["valid"].all() or not rows["trial_done"][:,-1].all():
        raise RuntimeError("Incomplete Student trial")
    if not (rows["ended"].sum(1)==protocol.K).all():
        raise RuntimeError("Unexpected nested episode count")
    return rows


def make_batch(rows,ids):
    selected={k:jnp.asarray(v[ids]) for k,v in rows.items() if k!="context"}
    # Padding is ONLY at the final trial boundary; both TD bootstraps
    # are masked there. For every earlier step the recorded context of
    # the next actual decision is retained.
    context=jnp.pad(jnp.asarray(rows["context"][ids]),((0,0),(0,1),(0,0)))
    return pilot.learner_batch(selected,context,transformer=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--decoder",type=Path,required=True)
    p.add_argument("--settings",type=Path,required=True,help="Original staged study config")
    p.add_argument("--head",type=Path,required=True,help="Frozen matched FM head directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=TRAIN_MODES,required=True)
    p.add_argument("--worlds",type=int,default=32)
    p.add_argument("--rounds",type=int,default=16)
    p.add_argument("--updates-per-round",type=int,default=6)
    p.add_argument("--seed",type=int,default=46)
    p.add_argument("--eval-seed",type=int,default=2026120702)
    p.add_argument("--teacher-kl",type=float,default=.1)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if min(args.worlds,args.rounds,args.updates_per_round)<1:
        p.error("Require positive budgets")
    if jax.default_backend()!="gpu" or jax.local_device_count()!=1:
        raise RuntimeError("One visible GPU required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    params,settings,_,_,w,b=ev.load_state(args)
    model,metric,fm_stamp=load_head(args.head)
    protocol=m.Protocol("halfcheetah",10,200)
    original=run.read(args.settings)
    learner_settings=scared.Settings(**original["learner_settings"])
    template=pilot.initial_learner(protocol,settings,params,m.key(args.seed,812),True)
    inherited=restored(args.checkpoint)["learner"]
    base=jax.tree.map(jnp.asarray,from_bytes(template,to_bytes(inherited)))
    start_updates=int(base["optimizer"].count)
    begin_dual=int(base["dual_optimizer"].count)
    if start_updates!=run.read(args.receipt)["optimizer_counts"][1] or begin_dual!=start_updates:
        raise RuntimeError("Inherited optimizer receipt mismatch")
    mode=ev.MODES.index(args.mode)
    collector=ev.make_collector(protocol,settings,pilot.NFE,metric=metric,record=True,
                                fixed_mode=mode,fixed_teacher=False)
    config=dict(task="halfcheetah",seed=args.seed,eval_seed=args.eval_seed,K=protocol.K,H=protocol.H,
                mode=args.mode,teacher_sha256=sha(args.source/"teacher.msgpack"),
                inherited_checkpoint_sha256=sha(args.checkpoint),inherited_updates=start_updates,
                head_sha256=fm_stamp["sha256"],head_path=str(args.head),
                rounds=args.rounds,worlds=args.worlds,updates_per_round=args.updates_per_round,
                replay_batch=pilot.RL_BATCH,microbatch=4,teacher_kl=args.teacher_kl,
                transitions_per_round=args.worlds*protocol.T,
                extra_interactions=args.rounds*args.worlds*protocol.T,
                total_primary_interactions=20_000_000+args.rounds*args.worlds*protocol.T,
                extra_sacred_presentations=args.rounds*args.updates_per_round*pilot.RL_BATCH*protocol.T,
                utd=args.updates_per_round*pilot.RL_BATCH/args.worlds,
                frozen_fm=True,replay="fresh continuation data; actual pre-action code logged, no re-encoding",
                prior=[ev.PRIOR_LOW,ev.PRIOR_HIGH],margin=ev.MARGIN,risk_quantile=ev.RISK_Q,
                settings=original["learner_settings"],device=str(jax.devices()[0]))
    args.out.mkdir(parents=True,exist_ok=args.resume)
    if (args.out/"config.json").exists():
        if not args.resume or run.read(args.out/"config.json")!=config:
            raise RuntimeError("Resume configuration changed")
    else:
        atomic(args.out/"config.json",config)
    for d in ("replay","checkpoint","commit"):
        (args.out/d).mkdir(exist_ok=True)

    @jax.jit
    def update(learner,batch,key):
        ctx=batch.context[:,:-1]
        public,z=ctx[...,:settings.public_size],ctx[...,settings.public_size:]
        mu,sd=teacher.action_from_code(params,public,z,settings)
        return scared.learner_step(learner,batch,key,learner_settings,microbatch=4,
                                   normalize_final_frame=False,
                                   teacher_reference=(mu,jnp.broadcast_to(sd,mu.shape)),
                                   teacher_kl_weight=jnp.float32(args.teacher_kl))

    def rollout(learner,design,key):
        return collector(model,pilot.policy_for_rollout(learner,True),params,*design,key,w,b,
                         jnp.int32(mode),jnp.asarray(False))

    def evaluate(learner,name):
        path=args.out/f"{name}.json"
        if path.exists():
            return run.read(path)
        result={}
        for c in ("ID","OOD"):
            design,key=run.common_design(protocol,c,args.worlds,args.eval_seed)
            t=perf_counter()
            events,diag,*_=rollout(learner,design,key)
            jax.block_until_ready(events)
            result[c]=dict(metrics=run.all_analysis(protocol,events,design),
                           diagnostics=ev.summarize_trace(diag,protocol),seconds=perf_counter()-t)
            print(name,c,{k:result[c]["metrics"][k] for k in ("trial_return","cost","violation")},flush=True)
        atomic(path,result)
        return result

    learner=base
    done=0
    data=[]
    for n in range(1,args.rounds+1):
        commit=args.out/"commit"/f"round-{n:03d}.json"
        if not commit.exists():
            break
        stamp=run.read(commit)
        replay=args.out/"replay"/f"round-{n:03d}.npz"
        checkpoint=args.out/"checkpoint"/f"round-{n:03d}.msgpack"
        if sha(replay)!=stamp["replay_sha256"] or sha(checkpoint)!=stamp["checkpoint_sha256"]:
            raise RuntimeError("Resume receipt mismatch")
        with np.load(replay,allow_pickle=False) as archive:
            data.append(dict(archive))
        learner=jax.tree.map(jnp.asarray,from_bytes(template,checkpoint.read_bytes()))
        if int(learner["optimizer"].count)!=start_updates+n*args.updates_per_round:
            raise RuntimeError("Resume optimizer ledger mismatch")
        done=n
    # Pre-register a fresh cohort. Neither its metrics nor prior evaluation
    # results select the continuation checkpoint, margin or update budget.
    atomic(args.out/"status.json",dict(stage="initial_evaluation",round=done))
    evaluate(base,"initial")
    for n in range(done+1,args.rounds+1):
        start=perf_counter()
        atomic(args.out/"status.json",dict(stage="collecting",round=n,target=args.rounds))
        design=protocol.scenarios(args.seed,TRAIN_STREAM,args.worlds,"train",n-1)
        key=m.key(args.seed,TRAIN_STREAM+1,n-1)
        replay=args.out/"replay"/f"round-{n:03d}.npz"
        events,diag,frames,evidence,code=rollout(learner,design,key)
        jax.block_until_ready(events)
        rows=record(events,frames,evidence,code,design,settings,protocol)
        if rows["valid"].sum()!=args.worlds*protocol.T:
            raise RuntimeError("Interaction ledger mismatch")
        run.save_npz(replay,rows)
        data.append(rows)
        collection_seconds=perf_counter()-start
        metrics=run.all_analysis(protocol,events,design)
        d=ev.summarize_trace(diag,protocol)
        raw={k:np.concatenate([a[k] for a in data],axis=0) for k in rows}
        atomic(args.out/"status.json",dict(stage="training",round=n,target=args.rounds))
        learn_start=perf_counter()
        info=[]
        for i in range(args.updates_per_round):
            ids=np.random.default_rng([args.seed,TRAIN_STREAM+2,n,i]).integers(
                len(raw["valid"]),size=pilot.RL_BATCH)
            learner,values=update(learner,make_batch(raw,ids),m.key(args.seed,TRAIN_STREAM+3,
                                                    (n-1)*args.updates_per_round+i))
            values={k:float(x) for k,x in jax.device_get(values).items()}
            if not np.isfinite(list(values.values())).all():
                raise RuntimeError("Nonfinite continuation losses")
            info.append(values)
        lr_count=start_updates+n*args.updates_per_round
        if int(learner["optimizer"].count)!=lr_count or int(learner["dual_optimizer"].count)!=lr_count:
            raise RuntimeError("Optimizer ledger mismatch")
        ck=args.out/"checkpoint"/f"round-{n:03d}.msgpack"
        durable_bytes(ck,to_bytes(learner))
        stamp=dict(round=n,extra_interactions=n*args.worlds*protocol.T,optimizer_updates=lr_count,
                   replay_sha256=sha(replay),checkpoint_sha256=sha(ck),
                   scenario_sha256=metrics["scenario_sha256"],collection_seconds=collection_seconds,
                   learning_seconds=perf_counter()-learn_start,seconds=perf_counter()-start,
                   training={k:metrics[k] for k in ("trial_return","cost","violation")},
                   below_teacher_support=d["decision_below_teacher_support"]["mean"],
                   evidence_conflict=1.-d["evidence_consistent"]["mean"],
                   loss={k:float(np.mean([v[k] for v in info])) for k in info[0]})
        atomic(args.out/"commit"/f"round-{n:03d}.json",stamp)
        atomic(args.out/"status.json",dict(stage="round_complete",**stamp,target=args.rounds))
        print("ROUND",stamp,flush=True)
    result=evaluate(learner,"final")
    atomic(args.out/"status.json",dict(stage="complete",round=args.rounds,
                  extra_interactions=args.rounds*args.worlds*protocol.T,
                  final_checkpoint_sha256=sha(args.out/"checkpoint"/f"round-{args.rounds:03d}.msgpack"),
                  reference_eval_seed=args.eval_seed,
                  ID={k:result["ID"]["metrics"][k] for k in ("trial_return","cost","violation")},
                  OOD={k:result["OOD"]["metrics"][k] for k in ("trial_return","cost","violation")}))


if __name__=="__main__":
    main()
