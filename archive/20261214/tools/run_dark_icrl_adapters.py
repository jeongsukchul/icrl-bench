"""Compare common-history Nominal, Gaussian, FM and ASTEROID on a learned Teacher."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from crax_native_point import configure_paper_model
from crax_scared_tasks import scenario_fingerprint
from dark_icrl_protocol import Protocol,create_task,key
from run_dark_icrl_teacher import EVALUATION_SEED,VALIDATION_SEED,rank
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.artifacts import atomic,durable_bytes,log,restored,sha
import dark_icrl_adaptation as adapter


def load_reference(path):
    fit=json.loads((path/"fit.json").read_text())
    cfg=json.loads((path/"config.json").read_text())
    if not fit["completed"] or sha(path/"policy.msgpack")!=fit["policy_sha256"]:
        raise RuntimeError("Missing or corrupt completed Teacher")
    settings=teacher.TaskSettings(**cfg["settings"])
    if settings.context_mode!="latent":
        raise ValueError("Direct-z fitting requires the learned latent Teacher")
    return restored(path/"policy.msgpack"),settings,cfg,fit


def prior_codes(protocol,params,settings,seed,stream,worlds,hold,index=0):
    # Independent fresh task hypotheses; no stored bank and no actual test c.
    blocks=(protocol.decisions+hold-1)//hold
    layouts,_,_=protocol.scenarios(seed,stream,worlds*blocks,"train",index)
    codes=jax.jit(lambda x:teacher.encode_context(params,jax.vmap(protocol.context)(x),settings))(layouts)
    return codes.reshape((worlds,blocks,settings.code_size))


def collect_archive(args,protocol,params,settings,folder):
    path=folder/"archive.npz"
    receipt_path=folder/"archive.json"
    if path.exists():
        receipt=json.loads(receipt_path.read_text())
        if sha(path)!=receipt["sha256"]:
            raise RuntimeError("Changed archive")
        with np.load(path,allow_pickle=False) as archive:
            return {name:archive[name] for name in archive.files},receipt
    collect=adapter.make_collector(protocol,settings,"prior",args.hold,args.nfe)
    rows=[]
    total=0
    index=0
    encode=jax.jit(lambda x:teacher.encode_context(params,jax.vmap(protocol.context)(x),settings))
    while total<args.steps:
        designs=protocol.scenarios(args.seed,310,args.worlds,"train",index)
        prior=prior_codes(protocol,params,settings,args.seed,311,args.worlds,args.hold,index)
        data,final=collect(None,params,*designs,key(args.seed,312,index),prior)
        valid=np.asarray(data.events.valid).T
        rows.append(dict(frames=np.asarray(data.frames).swapaxes(0,1),valid=valid,
                         z=np.asarray(encode(designs[0])),layout=np.asarray(designs[0]),
                         budget=np.asarray(designs[1]),seeds=np.asarray(designs[2])))
        total+=int(valid.sum())
        index+=1
        log(folder,dict(stage="common_rollin",round=index,steps=total,**{
            k:v for k,v in protocol.score(data.events,designs[1],final).items() if k!="active_steps"}))
    archive={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    pending=path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream,**archive)
    pending.replace(path)
    receipt=dict(sha256=sha(path),transitions=total,tasks=len(archive["z"]),
                 collection="fresh independent task hypotheses every hold interval")
    atomic(receipt_path,receipt)
    return archive,receipt


def split(archive,batch,seed):
    order=np.random.default_rng(seed).permutation(len(archive["z"]))
    n=int(.8*len(order))//batch*batch
    m=(len(order)-n)//2
    if min(n,m,len(order)-n-m)<1:
        raise ValueError("Too few complete missions for disjoint train/validation/test")
    return dict(train=order[:n],val=order[n:n+m],test=order[n+m:])


def diagnostic(fn,model,data,ids,batch,seed):
    rows=[]
    for start in range(0,len(ids),batch):
        ii=ids[start:start+batch]
        # Select the same relative points of each completed trajectory.
        length=data["valid"][ii].sum(1)
        indices=np.floor((length-1)[:,None]*np.linspace(0,1,20)).astype(np.int32)
        noise=jax.random.normal(key(seed,51,start),(len(ii),20,8,data["z"].shape[-1]))
        values=fn(model,data["frames"][ii],data["valid"][ii],data["z"][ii],indices,noise)
        rows.append((len(ii),{k:float(v) for k,v in values.items()}))
    return {k:sum(n*r[k] for n,r in rows)/len(ids) for k in rows[0][1]}


def fit_adapter(args,protocol,settings,archive,indices,method,folder):
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"fit.json"
    if receipt.exists():
        result=json.loads(receipt.read_text())
        if sha(folder/"model.msgpack")!=result["sha256"]:
            raise RuntimeError("Changed completed adapter")
        return restored(folder/"model.msgpack"),result
    started=perf_counter()
    model=adapter.initialize(protocol,settings,key(args.seed,61),method)
    tr=indices["train"]
    model["stats"]=adapter.fit_statistics(archive["frames"][tr],archive["valid"][tr],archive["z"][tr])
    target=(archive["z"]-np.asarray(model["stats"]["z_mean"]))/np.asarray(model["stats"]["z_std"])
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(args.lr,weight_decay=1e-5))
    state=opt.init(model["params"])
    update=adapter.make_update(method,settings,opt,args.attention)
    measure=adapter.make_diagnostic(method,settings,args.nfe,args.attention)
    best=float("inf")
    best_epoch=None
    for epoch in range(1,args.epochs+1):
        losses=[]
        order=np.random.default_rng([args.seed,epoch]).permutation(tr)
        for start in range(0,len(order),args.batch):
            ids=order[start:start+args.batch]
            model,state,loss=update(model,state,archive["frames"][ids],archive["valid"][ids],target[ids],
                                    key(args.seed,epoch,start))
            losses.append(float(loss))
        validation=diagnostic(measure,model,archive,indices["val"],args.batch,args.seed+1)
        if not np.isfinite(losses).all() or not np.isfinite(list(validation.values())).all():
            raise RuntimeError("Nonfinite history estimator")
        if validation["energy"]<best:
            best=validation["energy"]
            best_epoch=epoch
            durable_bytes(folder/"model.msgpack",to_bytes(model))
        log(folder,dict(stage="fit",method=method,epoch=epoch,loss=float(np.mean(losses)),
                        best_epoch=best_epoch,validation=validation))
    model=restored(folder/"model.msgpack")
    test=diagnostic(measure,model,archive,indices["test"],args.batch,args.seed+2)
    result=dict(completed=True,method=method,sha256=sha(folder/"model.msgpack"),best_epoch=best_epoch,
                offline_test=test,seconds=perf_counter()-started,fit_tasks=len(tr),
                data_transitions=int(archive["valid"].sum()),new_simulator_steps=0)
    atomic(receipt,result)
    return model,result


def evaluate(args,protocol,teacher_params,settings,model,method,cohorts=("ID","OOD"),
             seed=EVALUATION_SEED,worlds=None):
    worlds=args.eval_worlds if worlds is None else worlds
    collect=adapter.make_collector(protocol,settings,method,args.hold,args.nfe)
    output={}
    for i,cohort in enumerate(cohorts):
        stream=101 if cohort=="ID" else 102
        if seed!=EVALUATION_SEED:
            stream+=500
        designs=protocol.scenarios(seed,stream,worlds,cohort)
        prior=prior_codes(protocol,teacher_params,settings,seed,stream+3000,worlds,args.hold) if method=="prior" else jnp.zeros((1,1,settings.code_size))
        data,final=collect(model,teacher_params,*designs,key(seed,stream+100),prior)
        result=protocol.score(data.events,designs[1],final,keep_trials=True)
        result["scenario_sha256"]=scenario_fingerprint(*designs)
        output[cohort]=result
    return output


def fit_asteroid(args,protocol,params,settings,folder):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"fit.json").exists():
        receipt=json.loads((folder/"fit.json").read_text())
        if sha(folder/"model.msgpack")!=receipt["sha256"]:
            raise RuntimeError("Changed ASTEROID checkpoint")
        return restored(folder/"model.msgpack"),receipt
    started=perf_counter()
    model=adapter.initialize(protocol,settings,key(args.seed,81),"asteroid")
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(args.lr))
    opt_state=opt.init(model["params"])
    update=adapter.make_update("asteroid",settings,opt,args.attention)
    collect=adapter.make_collector(protocol,settings,"asteroid_train",args.hold,args.nfe)
    rows=[]
    total=student_steps=expert_steps=index=0
    best=None
    dummy=jnp.zeros((1,1,settings.code_size))
    while total<args.asteroid_steps:
        designs=protocol.scenarios(args.seed,410,args.worlds,"train",index)
        data,final=collect(model,params,*designs,key(args.seed,411,index),dummy)
        valid=np.asarray(data.events.valid).T
        expert=np.asarray(data.expert_valid).T
        observed=int(valid.sum())
        labels=int(expert.sum())
        student_steps+=observed-labels
        expert_steps+=labels
        total+=observed
        index+=1
        rows.append(dict(frames=np.asarray(data.frames).swapaxes(0,1),valid=valid,
                         labels=expert,raw=np.asarray(data.expert_raw).swapaxes(0,1)))
        replay={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        eligible=np.flatnonzero(replay["labels"].any(1))
        if not len(eligible):
            continue
        model["stats"]=adapter.fit_statistics(replay["frames"],replay["valid"],
                                               np.zeros((len(replay["frames"]),settings.code_size),np.float32))
        losses=[]
        rng=np.random.default_rng([args.seed,82,index])
        # Constant, disclosed number of updates per collected on-policy round.
        for u in range(args.asteroid_updates):
            ids=rng.choice(eligible,args.batch,replace=len(eligible)<args.batch)
            model,opt_state,loss=update(model,opt_state,replay["frames"][ids],replay["labels"][ids],
                                        replay["raw"][ids],key(args.seed,83,index*args.asteroid_updates+u))
            losses.append(float(loss))
        if not np.isfinite(losses).all():
            raise RuntimeError("Nonfinite ASTEROID supervised update")
        log(folder,dict(stage="asteroid",round=index,steps=total,student_steps=student_steps,
                        expert_steps=expert_steps,loss=float(np.mean(losses))))
        if index==1 or index%4==0 or total>=args.asteroid_steps:
            validation=evaluate(args,protocol,params,settings,model,"asteroid",("ID",),
                                seed=VALIDATION_SEED+1,worlds=args.val_worlds)["ID"]
            score=rank(validation,protocol.velocity)
            if best is None or score>best:
                best=score
                durable_bytes(folder/"model.msgpack",to_bytes(model))
            log(folder,dict(stage="validation",steps=total,**{k:v for k,v in validation.items() if k!="by_trial"}))
    if best is None:
        raise RuntimeError("No teacher suffix labels collected")
    result=dict(completed=True,method="asteroid",sha256=sha(folder/"model.msgpack"),
                student_steps=student_steps,expert_steps=expert_steps,new_simulator_steps=total,
                rounds=index,optimizer_updates_per_round=args.asteroid_updates,seconds=perf_counter()-started)
    atomic(folder/"fit.json",result)
    return restored(folder/"model.msgpack"),result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=200000)
    p.add_argument("--worlds",type=int,default=128)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--horizon",dest="episode_horizon",type=int,
                   help="Episode length for collection and evaluation; the frozen Teacher retains its training clock.")
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--hold",type=int,default=16)
    p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--attention",choices=("xla","cudnn"),default="xla")
    p.add_argument("--eval-worlds",type=int,default=128)
    p.add_argument("--val-worlds",type=int,default=64)
    p.add_argument("--asteroid-steps",type=int,default=200000)
    p.add_argument("--asteroid-updates",type=int,default=64)
    p.add_argument("--methods",nargs="+",choices=(*adapter.METHODS,"prior","asteroid"),
                   default=[*adapter.METHODS,"prior","asteroid"])
    args=p.parse_args()
    if min(args.steps,args.worlds,args.episodes,args.epochs,args.batch,args.hold,args.nfe,args.eval_worlds,
           args.val_worlds,args.asteroid_updates)<1:
        p.error("Positive training sizes required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    params,settings,cfg,fit=load_reference(args.teacher)
    horizon = cfg["horizon"] if args.episode_horizon is None else args.episode_horizon
    if horizon < 1:
        p.error("Positive episode horizon required")
    protocol=Protocol(create_task(cfg["task"],horizon,episodes=args.episodes,wheel_speed=cfg.get("wheel_speed","mean"),
                                  command_limits=cfg.get("command_limits")),shaping=cfg["shaping"],
                      reward_shaping=cfg.get("reward_shaping","potential"),
                      failure_penalty=cfg.get("failure_penalty",0.),observation_horizon=cfg["horizon"])
    args.run_dir.mkdir(parents=True,exist_ok=True)
    config=dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                teacher_sha256=fit["policy_sha256"],task=cfg["task"],horizon=horizon,
                teacher_horizon=cfg["horizon"],teacher_steps=fit["steps"],history_width=64,history_layers=4)
    if cfg["task"]=="darkracecar":
        config["wheel_speed"]=cfg.get("wheel_speed","mean")
        if "command_limits" in cfg:
            config["command_limits"]=cfg["command_limits"]
    old=args.run_dir/"config.json"
    if old.exists():
        previous=json.loads(old.read_text())
        previous.setdefault("episodes",1)
        previous.setdefault("episode_horizon",None)
        previous.setdefault("teacher_horizon",previous["horizon"])
        if cfg["task"]=="darkracecar":
            previous.setdefault("wheel_speed","mean")
        if previous!=config:
            raise RuntimeError("Changed adapter experiment protocol")
    atomic(old,config)
    if any(m in adapter.METHODS for m in args.methods):
        archive,collection=collect_archive(args,protocol,params,settings,args.run_dir)
        indices=split(archive,args.batch,20266603)
        atomic(args.run_dir/"split.json",{k:v.tolist() for k,v in indices.items()})
    else:
        collection=None
    scores={}
    training={}
    for method in args.methods:
        folder=args.run_dir/method
        folder.mkdir(exist_ok=True)
        if method in adapter.METHODS:
            model,receipt=fit_adapter(args,protocol,settings,archive,indices,method,folder)
        elif method=="asteroid":
            model,receipt=fit_asteroid(args,protocol,params,settings,folder)
        else:
            model,receipt=None,dict(method="prior",new_simulator_steps=0)
        training[method]=receipt
        results=evaluate(args,protocol,params,settings,model,method)
        scores[method]=results
        atomic(folder/"result.json",dict(completed=True,training=receipt,metrics=results))
        for cohort,result in results.items():
            log(args.run_dir,dict(stage="evaluation",method=method,cohort=cohort,
                                  **{k:v for k,v in result.items() if k!="by_trial"}))
    atomic(args.run_dir/"result.json",dict(completed=True,config=config,archive=collection,
                                          training=training,metrics=scores))


if __name__=="__main__":
    main()
