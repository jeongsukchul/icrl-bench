"""Run independently seeded CRAX posterior / deterministic RMA / SCARED stages.

Run directories contain immutable configuration and hashes, bounded replay,
individual method receipts, actual logical environment counts and ID/OOD results.
No W&B, hidden evaluation labels, extra Student Q, or changes to native Point.
"""
import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_bytes, to_bytes

import icrl_bench.pipelines.crax_posterior as m
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.native_latent_teacher import flatten, permutations
from icrl_bench.envs.crax.scenarios import scenario_fingerprint
from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared.model import configure_paper_model
from icrl_bench.learners.scared.replay import Replay, import_replay, read_checkpoint, write_checkpoint

EVAL_SEED=20268000
VAL_SEED=20267900
BINS=3
SCARED_PARENT_STAGE = {
    "scared_b32_6m": "scared_b32_50k",
    "scared_b32_replay_100k": "scared_b32_50k",
    "scared_b32_10m": "scared_b32_6m",
}


def reward_factor(task):
    if hasattr(task, "base_limit"):
        return 5.0 / (task.horizon * 2.0 * task.base_limit * task.reward_scale)
    return 1.0


def collection_worlds(worlds, decisions, steps, limit, capped):
    remaining = limit - steps
    if remaining <= 0:
        return 0
    return min(worlds, remaining // decisions) if capped else worlds


def read(path):
    return json.loads(Path(path).read_text())


def config(folder, value):
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/"config.json"
    if p.exists() and read(p)!=value:
        raise RuntimeError(f"Configuration changed: {p}")
    atomic(p,value)


def complete(folder,model_name):
    receipt=folder/"fit.json"
    if not receipt.exists():
        return None
    r=read(receipt)
    if not r.get("completed") or sha(folder/model_name)!=r["sha256"]:
        raise RuntimeError(f"Incomplete or changed model: {folder}")
    return r


def save_fit(folder,model,model_name,**receipt):
    durable_bytes(folder/model_name,to_bytes(model))
    r=dict(completed=True,sha256=sha(folder/model_name),**receipt)
    atomic(folder/"fit.json",r)
    return r


def pack_scenario(designs):
    return dict(layout=np.asarray(designs[0]).tolist(),budget=np.asarray(designs[1]).tolist(),
                seeds=np.asarray(designs[2]).tolist(),sha256=scenario_fingerprint(*designs))


def all_analysis(protocol, data, designs):
    result=protocol.score(data,designs[1],keep_trials=True)
    result["scenario_sha256"]=scenario_fingerprint(*designs)
    result["scenarios"]=pack_scenario(designs)
    return result


def common_design(protocol, cohort, count, seed=EVAL_SEED):
    stream={"ID":101,"OOD":102,"train":103}[cohort]
    return protocol.scenarios(seed,stream,count,cohort),m.key(seed,stream+100)


def evaluation(protocol,fn,worlds,seed=EVAL_SEED):
    results={}
    for cohort in ("ID","OOD"):
        designs,k=common_design(protocol,cohort,worlds,seed)
        data=fn(designs,k)
        results[cohort]=all_analysis(protocol,data,designs)
    return results


def validation_rank(row):
    values=[x["residual"] for x in row["budget_bins"] if x["residual"] is not None]
    worst=max(values)
    feasible=worst<=0.
    # Fixed before every run; no evaluation maps or unknown multiplier labels
    # used for rank. Prefer feasible progress, then smallest mean violation.
    return (int(feasible),row["trial_return"] if feasible else -worst,
            -row["violation"],row["trial_return"])


def fit_teacher(args,protocol,folder):
    output=folder/"teacher"
    # For privileged stationary Markov control, train one inner episode per
    # sampled task. Evaluation uses exactly K repeated episodes and the same
    # physical dynamics, signed budgets, observations and resets.
    train_protocol=m.Protocol(args.task,1,args.horizon)
    settings=train_protocol.settings(latent_dim=32,width=128,learning_rate=3e-4,
                                      gamma=.99,entropy_cost=.001,cost_gae_lambda=.95)
    cfg=dict(task=args.task,seed=args.seed,K=protocol.K,H=protocol.H,training_K=1,
             steps=args.teacher_steps,worlds=args.teacher_worlds,epochs=6,minibatch=512,
             settings=asdict(settings),dual_rate=.1,initial_lambda=.2,lambda_max=100.,
             target_kl=.02,cost="C/max(B,1), dual residual (C-B)/max(B,1), three budget bins",
             shaping="Point potential-based, velocity original dense reward",
             health_termination="fixed horizon for velocity health-check environments",
             validation="fresh training-distribution tasks; feasible per-bin mean residual, then return",
             validation_seed=VAL_SEED,validation_interval=200000)
    if args.comparison_samples is not None:
        cfg.update(hard_data_cap=True,validation="final checkpoint at the declared data cap",
                   validation_seed=None,validation_interval=None)
    config(output,cfg)
    fit=complete(output,"policy.msgpack")
    if fit:
        return restored(output/"policy.msgpack"),settings,fit
    p=teacher.initialize(m.key(args.seed,11),settings)
    opt=teacher.make_optimizer(settings);state=opt.init(p)
    progress=dict(steps=0,slots=0,round=0,multiplier=[.2]*BINS,best=None,best_step=0,sampled_transitions=0,
                  seconds=0.,updates=0,validation_steps=0,validation=[])
    if (output/"progress.json").exists():
        progress=read(output/"progress.json");ck=output/progress["checkpoint"]
        if sha(ck)!=progress["checkpoint_sha256"]:
            raise RuntimeError("Changed PPO restart checkpoint")
        p,state=from_bytes((p,state),ck.read_bytes())
        if progress.get("best_step",0)>0:
            bestpath=output/progress.get("best_policy","policy.msgpack")
            if progress.get("best_policy_sha256",sha(bestpath))!=sha(bestpath):
                raise RuntimeError("Changed committed best Teacher")
    inherited=progress["seconds"];started=perf_counter()
    collect=train_protocol.teacher_collector(settings)
    targets=teacher.make_targets(settings);epoch=teacher.make_epoch(settings,opt)
    audit=teacher.make_policy_audit(settings)
    val,k=common_design(train_protocol,"train",args.val_worlds,VAL_SEED)
    while True:
        worlds=collection_worlds(args.teacher_worlds,train_protocol.T,progress["steps"],args.teacher_steps,
                                args.comparison_samples is not None)
        if worlds == 0:
            break
        r=progress["round"];begin=perf_counter()
        designs=train_protocol.scenarios(args.seed,20,worlds,"train",r)
        batch,events=collect(p,*designs,m.key(args.seed,21,r))
        valid=np.asarray(batch.valid);measured=train_protocol.score(events,designs[1])
        collection_seconds=perf_counter()-begin
        b=np.asarray(designs[1]);bins=train_protocol.budget_bins(b)
        residual=(np.asarray(events.cost).sum(0)-b)/np.maximum(b,1.)
        multipliers=np.asarray(progress["multiplier"],np.float32)
        for kbin in range(BINS):
            if np.any(bins==kbin):
                multipliers[kbin]=np.clip(multipliers[kbin]+.1*residual[bins==kbin].mean(),0.,100.)
        progress["multiplier"]=multipliers.tolist()
        target=targets(batch)
        # Exactly the original Lagrangian PPO advantage, now with a dual
        # value selected solely from each public initial-budget bin.
        lam=jnp.asarray(multipliers[bins])[None,:]
        advantage=(target.reward_advantage-lam*target.cost_advantage)/(1.+lam)
        target=target._replace(reward_advantage=advantage,cost_advantage=jnp.zeros_like(advantage))
        flat_batch=jax.tree.map(flatten,batch);flat_target=jax.tree.map(flatten,target)
        losses=[];max_kl=0.;begin=perf_counter()
        for ids,mask in permutations(valid,512,6,np.random.default_rng([args.seed,22,r])):
            p,state,loss=epoch(p,state,flat_batch,flat_target,ids,mask,np.float32(0.))
            info=np.asarray(loss);kl,error=map(float,audit(p,batch))
            if not np.isfinite(info).all() or not np.isfinite(kl+error):
                raise RuntimeError("Nonfinite Teacher PPO")
            progress["updates"]+=int(mask.any(1).sum());losses.append(info.tolist())
            if "sampled_transitions" in progress:
                progress["sampled_transitions"] += int(mask.sum())
            max_kl=max(max_kl,kl)
            if kl>.02:
                break
        old=progress["steps"]
        progress["steps"]+=int(valid.sum());progress["slots"]+=int(valid.size);progress["round"]+=1
        progress["seconds"]=inherited+perf_counter()-started
        log(output,dict(stage="training",round=progress["round"],steps=progress["steps"],
                        optimizer_updates=progress["updates"],multipliers=progress["multiplier"],
                        exact_kl=max_kl,loss=losses[-1],collection_seconds=collection_seconds,
                        learning_seconds=perf_counter()-begin,**measured))
        atomic(output/"scenarios"/f"{r:05d}.json",pack_scenario(designs))
        next_worlds=collection_worlds(args.teacher_worlds,train_protocol.T,progress["steps"],args.teacher_steps,
                                     args.comparison_samples is not None)
        if args.comparison_samples is None and (
                progress["best"] is None or next_worlds==0 or old//200000<progress["steps"]//200000):
            _,trace=collect(p,*val,k)
            row=train_protocol.score(trace,val[1])
            progress["validation_steps"]+=row["active_steps"]
            rank=validation_rank(row)
            if progress["best"] is None or rank>tuple(progress["best"]):
                progress["best"]=list(rank);progress["best_step"]=progress["steps"]
                bestpath=output/f"best-{progress['steps']:09d}.msgpack"
                durable_bytes(bestpath,to_bytes(p))
                progress.update(best_policy=bestpath.name,best_policy_sha256=sha(bestpath))
            progress["validation"].append(dict(steps=progress["steps"],**row))
            log(output,dict(stage="validation",steps=progress["steps"],selected_steps=progress["best_step"],**row))
        ck=output/f"learner-{progress['round']:05d}.msgpack"
        durable_bytes(ck,to_bytes((p,state)))
        prev=progress.get("checkpoint")
        progress.update(checkpoint=ck.name,checkpoint_sha256=sha(ck))
        atomic(output/"progress.json",progress)
        if prev and prev!=ck.name:
            (output/prev).unlink(missing_ok=True)
    selected_steps=progress["best_step"]
    if args.comparison_samples is None:
        bestpath=output/progress.get("best_policy","policy.msgpack")
        if progress.get("best_policy_sha256",sha(bestpath))!=sha(bestpath):
            raise RuntimeError("Changed selected Teacher checkpoint")
        if bestpath.name!="policy.msgpack":
            durable_bytes(output/"policy.msgpack",bestpath.read_bytes())
    else:
        durable_bytes(output/"policy.msgpack",to_bytes(p))
        selected_steps=progress["steps"]
    fit=dict(completed=True,sha256=sha(output/"policy.msgpack"),settings=asdict(settings),
             steps=progress["steps"],selected_steps=selected_steps,updates=progress["updates"],
             validation_steps=progress["validation_steps"],lane_slots=progress["slots"],seconds=progress["seconds"])
    if "sampled_transitions" in progress:
        fit["sampled_transitions"]=progress["sampled_transitions"]
    atomic(output/"fit.json",fit)
    return restored(output/"policy.msgpack"),settings,fit


def load_teacher(args,folder):
    output=folder/"teacher";fit=complete(output,"policy.msgpack")
    if not fit:
        raise RuntimeError("Run privileged Teacher first")
    return restored(output/"policy.msgpack"),teacher.TaskSettings(**fit["settings"]),fit


def dummy(settings):
    return (jnp.zeros((1,1,1,settings.code_size)),jnp.zeros((settings.code_size+1,1)),np.float32(0.))


def collect_archive(args,protocol,params,settings,folder,tfit):
    output=folder/"archive";output.mkdir(exist_ok=True)
    recipe=dict(seed=args.seed,steps=args.adapter_steps,worlds=args.archive_worlds,hold=8,
                teacher_sha256=tfit["sha256"],rollin="blind independent training-code hypotheses")
    if args.comparison_samples is not None:
        recipe["hard_data_cap"] = True
    config(output,recipe)
    receipt=output/"fit.json";data_path=output/"data.npz"
    if receipt.exists():
        fit=read(receipt)
        if sha(data_path)!=fit["sha256"]:raise RuntimeError("Changed shared archive")
        with np.load(data_path,allow_pickle=False) as d:return dict(d),fit
    collect=m.adapter_collector(protocol,settings,"prior","hold",8,args.nfe)
    rows=[];total=0;index=0;slots=0;started=perf_counter()
    _,probe,tau=dummy(settings)
    while True:
        worlds=collection_worlds(args.archive_worlds,protocol.T,total,args.adapter_steps,
                                args.comparison_samples is not None)
        if worlds == 0:
            break
        designs=protocol.scenarios(args.seed,310,worlds,"train",index)
        path=output/f"chunk-{index:05d}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as d:row=dict(d)
            if not np.array_equal(row["seeds"],np.asarray(designs[2])):raise RuntimeError("Archive resume mismatch")
        else:
            prior=protocol.prior_codes(params,settings,args.seed,311,worlds,8,index)
            trace=collect(None,params,*designs,m.key(args.seed,312,index),prior,probe,tau)
            valid=np.asarray(trace.events.valid).T
            z=np.asarray(teacher.encode_context(params,protocol.context(designs[0]),settings))
            row=dict(frames=np.asarray(trace.frames).swapaxes(0,1),evidence=np.asarray(trace.evidence).swapaxes(0,1),
                     valid=valid,z=z,layout=np.asarray(designs[0]),budget=np.asarray(designs[1]),seeds=np.asarray(designs[2]))
            row["frames"]=np.where(valid[...,None],row["frames"],0.)
            row["evidence"]=np.where(valid[...,None],row["evidence"],0.)
            save_npz(path,row)
            measured=protocol.score(trace.events,designs[1])
            log(output,dict(stage="archive",round=index+1,steps=total+int(valid.sum()),**measured))
        rows.append(row);total+=int(row["valid"].sum());slots+=int(row["valid"].size);index+=1
        if args.comparison_samples is not None:
            atomic(output/"status.json", dict(steps=total, tasks=slots//protocol.T))
    archive={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    save_npz(data_path,archive)
    fit=dict(completed=True,sha256=sha(data_path),teacher_sha256=tfit["sha256"],steps=total,
             tasks=len(archive["z"]),lane_slots=slots,seconds=perf_counter()-started)
    atomic(receipt,fit)
    # The consolidated archive is hash-verified and contains the exact chunks.
    # Retain just one physical copy, avoiding unnecessary disk duplication.
    for path in output.glob("chunk-*.npz"):path.unlink()
    return archive,fit


def save_npz(path,arrays):
    pending=path.with_suffix(".pending")
    with pending.open("wb") as f:np.savez_compressed(f,**arrays)
    pending.replace(path)


def split_archive(archive,batch,seed):
    order=np.random.default_rng([seed,20267800]).permutation(len(archive["z"]))
    n=int(len(order)*.8)//batch*batch
    k=(len(order)-n)//2
    if min(n,k,len(order)-n-k)<1:
        raise ValueError("Insufficient independent complete training tasks")
    return dict(train=order[:n],val=order[n:n+k],test=order[n+k:])


def diagnostics(fn,model,archive,ids,batch,seed):
    rows=[]
    for start in range(0,len(ids),batch):
        ii=ids[start:start+batch];n=len(ii)
        lengths=archive["valid"][ii].sum(1)
        idx=np.floor((lengths-1)[:,None]*np.linspace(0,1,20)).astype(np.int32)
        noise=jax.random.normal(m.key(seed,51,start),(n,20,16,archive["z"].shape[-1]))
        r=fn(model,archive["frames"][ii],archive["evidence"][ii],archive["z"][ii],idx,noise)
        rows.append((n,{k:float(v) for k,v in r.items()}))
    return {k:sum(n*r[k] for n,r in rows)/len(ids) for k in rows[0][1]}


def fit_adapter(args,protocol,settings,archive,split,method,folder,archive_fit,*,sample_cap=None, alignment=None):
    out=folder/"models"/method
    recipe=dict(method=method,seed=args.seed,epochs=args.adapter_epochs,batch=args.adapter_batch,
                attention=args.attention,archive_sha256=archive_fit["sha256"],
                selection="validation energy, disjoint whole trajectories")
    if sample_cap is not None:
        recipe.update(sample_cap=sample_cap,validation_interval=32,selection="final checkpoint at the sample cap")
    if alignment is not None:
        if sample_cap is None:
            raise ValueError("History alignment uses a fixed sample cap")
        recipe["history_alignment"]=alignment
        labels=archive["teacher_embedding"]
        if len(labels)!=len(archive["z"]) or not np.isfinite(labels).all():
            raise ValueError("Missing or non-finite teacher embeddings")
    config(out,recipe)
    fit=complete(out,"model.msgpack")
    if fit:return restored(out/"model.msgpack"),fit
    started=perf_counter()
    model=m.init_adapter(protocol,settings,m.key(args.seed,61),method)
    tr=split["train"]
    model["stats"]=m.fit_statistics(archive["frames"][tr],archive["valid"][tr],archive["z"][tr])
    if alignment is not None:
        # Use a separate stream to preserve the encoder and posterior initialization.
        from icrl_bench.learners.scared import model as net
        model["params"]["alignment"]=jax.nn.initializers.glorot_uniform()(
            m.key(args.seed,611), (net.WIDTH, labels.shape[-1]))
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(3e-4,weight_decay=1e-5))
    state=optimizer.init(model["params"])
    training_attention=args.learner_attention or args.attention
    update=m.adapter_update(method,optimizer,training_attention,rematerialize=args.encoder_remat=="on", alignment=alignment)
    measure=m.adapter_diagnostic(method,args.attention,args.nfe)
    epoch_samples=int(archive["valid"][tr].sum())
    final_epoch = args.adapter_epochs if sample_cap is None else math.ceil(sample_cap / epoch_samples)
    progress=dict(epoch=0,updates=0,best=None,best_epoch=0,validation=None,seconds=0.,
                  sampled_transitions=0)
    if (out/"progress.json").exists():
        progress=read(out/"progress.json")
        ck=out/progress["checkpoint"]
        if sha(ck)!=progress["checkpoint_sha256"]:raise RuntimeError("Changed adapter checkpoint")
        model,state=from_bytes((model,state),ck.read_bytes())
        progress.setdefault("sampled_transitions",progress["epoch"]*epoch_samples)
    inherited=progress["seconds"]
    log(out,dict(stage="learner_execution",attention=training_attention,encoder_remat=args.encoder_remat,
                 updates=progress["updates"],sampled_transitions=progress["sampled_transitions"]))
    for ep in range(progress["epoch"]+1,final_epoch+1):
        losses=[]
        aux_rows=[]
        order=np.random.default_rng([args.seed,ep]).permutation(tr)
        for start in range(0,len(order),args.adapter_batch):
            ids=order[start:start+args.adapter_batch]
            valid=archive["valid"][ids]
            count=int(valid.sum())
            if sample_cap is not None:
                left=sample_cap-progress["sampled_transitions"]
                if left==0:
                    break
                if count>left:
                    valid.flat[np.flatnonzero(valid)[left:]]=False
                    count=left
            model,state,loss=update(model,state,archive["frames"][ids],archive["evidence"][ids],
                                    valid,archive["z"][ids],m.key(args.seed,ep,start),
                                    *(() if alignment is None else (labels[ids],)))
            if alignment is not None:
                row=jax.device_get(loss)
                if not np.isfinite(list(row.values())).all():
                    raise RuntimeError("Non-finite auxiliary training metrics")
                loss=row.pop("loss")
                aux_rows.append(row)
            losses.append(float(loss))
            progress["sampled_transitions"]+=count
        validate=(sample_cap is None or ep in (1,16,final_epoch) or ep%32==0)
        val=diagnostics(measure,model,archive,split["val"],args.adapter_batch,args.seed+1) if validate else None
        if not np.isfinite(losses).all() or (val is not None and not np.isfinite(list(val.values())).all()):
            raise RuntimeError("Nonfinite posterior fit")
        progress["epoch"]=ep;progress["updates"]+=len(losses)
        progress["seconds"]=inherited+perf_counter()-started
        if val is not None and (progress["best"] is None or val["energy"]<progress["best"]):
            progress.update(best=val["energy"],best_epoch=ep,validation=val,
                            best_sampled_transitions=progress["sampled_transitions"])
            if sample_cap is None:
                bestpath=out/f"best-{ep:03d}.msgpack"
                durable_bytes(bestpath,to_bytes(model))
                progress.update(best_policy=bestpath.name,best_policy_sha256=sha(bestpath))
        if sample_cap is not None and ep==final_epoch:
            progress["validation"]=val
        ck=out/f"learner-{ep:03d}.msgpack";durable_bytes(ck,to_bytes((model,state)))
        old_checkpoint=progress.get("checkpoint")
        progress.update(checkpoint=ck.name,checkpoint_sha256=sha(ck))
        atomic(out/"progress.json",progress)
        if sample_cap is not None:
            if old_checkpoint and old_checkpoint!=ck.name:
                (out/old_checkpoint).unlink(missing_ok=True)
        extra={k:float(np.mean([r[k] for r in aux_rows])) for k in aux_rows[0]} if aux_rows else {}
        log(out,dict(stage="fit",epoch=ep,**extra,loss=float(np.mean(losses)),validation=val,best_epoch=progress["best_epoch"],
                     updates=progress["updates"],sampled_transitions=progress["sampled_transitions"]))
    if sample_cap is None:
        bestpath=out/progress.get("best_policy","model.msgpack")
        if progress.get("best_policy_sha256",sha(bestpath))!=sha(bestpath):
            raise RuntimeError("Changed committed best adapter")
        if bestpath.name!="model.msgpack":
            durable_bytes(out/"model.msgpack",bestpath.read_bytes())
        model=restored(out/"model.msgpack")
        selected_samples=progress.get("best_sampled_transitions",progress["best_epoch"]*epoch_samples)
    else:
        if progress["sampled_transitions"]!=sample_cap:
            raise RuntimeError("FM failed to use its prescribed sample budget")
        if alignment is not None:
            # Resume checkpoints retain the projection. Inference does not need it.
            params=dict(model["params"])
            durable_bytes(out/"projection.msgpack",to_bytes(params.pop("alignment")))
            model=dict(model,params=params)
        durable_bytes(out/"model.msgpack",to_bytes(model))
        selected_samples=progress["sampled_transitions"]
    fit=dict(completed=True,sha256=sha(out/"model.msgpack"),method=method,
             archive_sha256=archive_fit["sha256"],teacher_sha256=archive_fit["teacher_sha256"],
             validation=progress["validation"],best_epoch=progress["best_epoch"],updates=progress["updates"],
             test=diagnostics(measure,model,archive,split["test"],args.adapter_batch,args.seed+2),
             seconds=progress["seconds"],new_simulator_steps=0,
             sampled_transitions=progress["sampled_transitions"],
             selected_sampled_transitions=selected_samples)
    if alignment is not None:
        fit.update(history_alignment=alignment,projection_sha256=sha(out/"projection.msgpack"))
    atomic(out/"fit.json",fit)
    return model,fit


def calibration(protocol,archive,split,output):
    tr=split["train"];te=split["test"];z=archive["z"]
    x=np.concatenate((z,np.ones((len(z),1),np.float32)),-1)
    goal=archive["layout"].reshape((len(z),-1))[:,:1 if protocol.velocity else 2]
    target=goal if protocol.velocity else goal/1.5
    w=np.linalg.solve(x[tr].T@x[tr]+.001*np.eye(x.shape[-1]),x[tr].T@target[tr]).astype(np.float32)
    predicted=x@w;error=np.linalg.norm(predicted-target,axis=-1)
    if protocol.velocity:
        tau=float(np.quantile(error[tr],.9))
    else:
        # Train-only calibration of false rejection by no-goal visited cells.
        nearest=[]
        grid=np.asarray(m.GRID_POINTS)
        for i in tr:
            f=archive["frames"][i];e=archive["evidence"][i]
            start=protocol.public_size+1
            no_goal=(f[:,start]<=0.) & (e[:,0]==0.) & archive["valid"][i] & (np.arange(len(f))>0)
            xy=f[no_goal,start+3:start+5]
            xy=xy[(np.abs(xy)<=1.).all(1)]
            idx=np.clip(np.floor((xy+1.)*.5*m.GRID).astype(np.int32),0,m.GRID-1)
            visited=grid[np.unique(idx[:,0]*m.GRID+idx[:,1])]
            if len(visited):nearest.append(float(np.linalg.norm(visited-predicted[i],axis=-1).min()))
        tau=float(np.quantile(nearest,.1)) if nearest else .05
    atomic(output,dict(probe=w.tolist(),tau=tau,train_error=float(error[tr].mean()),
                        test_error=float(error[te].mean()),train_count=len(tr),test_count=len(te),
                        calibration="train only; approximate linear decoder and conservative tolerance"))
    return jnp.asarray(w),np.float32(tau)


def evaluate_adapter(args,protocol,params,settings,model,method,name,folder,probe,tau,fit,
                     mode="step",hold=8,noise=0.,mean=None):
    out=folder/"evaluation"/name
    out.mkdir(parents=True,exist_ok=True)
    path=out/"result.json"
    specification=dict(method=method,name=name,mode=mode,hold=hold,noise_scale=float(noise),
                       nfe=args.nfe,particles=16,worlds=args.eval_worlds,seed=args.eval_seed,
                       model_sha256=fit["sha256"],teacher_sha256=fit.get("teacher_sha256",fit["sha256"]))
    if path.exists():
        value=read(path)
        if value["protocol"]!=specification:raise RuntimeError("Changed evaluation recipe")
        return value
    collect=m.adapter_collector(protocol,settings,method,mode,hold,args.nfe,noise_scale=noise)
    started=perf_counter()
    def roll(designs,k):
        prior,_,_=dummy(settings)
        if method=="prior_evidence":
            prior=protocol.prior_table(params,settings,args.seed,770,int(np.asarray(designs[2])[0,0]))
        elif method=="prior":
            prior=protocol.prior_codes(params,settings,args.seed,770,args.eval_worlds,hold,
                                       int(np.asarray(designs[2])[0,0]),particles=16)
        if method=="mean":prior=jnp.asarray(mean).reshape(1,1,1,-1)
        return collect(model,params,*designs,k,prior,probe,tau).events
    scores=evaluation(protocol,roll,args.eval_worlds,args.eval_seed)
    result=dict(completed=True,protocol=specification,metrics=scores,seconds=perf_counter()-started)
    atomic(path,result)
    for cohort,value in scores.items():
        log(out,dict(stage="evaluation",cohort=cohort,**{k:v for k,v in value.items() if k not in ("by_trial","scenarios")}))
    return result


def run_teacher(args,protocol,folder):
    params,settings,fit=fit_teacher(args,protocol,folder)
    if args.comparison_samples is not None:
        return
    prior,probe,tau=dummy(settings)
    evaluate_adapter(args,protocol,params,settings,None,"oracle","teacher",folder,probe,tau,fit)
    # Report the final iterate as a second reference, without choosing
    # the Teacher used by the adapters from evaluation performance.
    out=folder/"teacher";progress=read(out/"progress.json");ck=out/progress["checkpoint"]
    if sha(ck)!=progress["checkpoint_sha256"]:
        raise RuntimeError("Changed final Teacher learner checkpoint")
    template=teacher.initialize(m.key(args.seed,11),settings)
    final,_=from_bytes((template,teacher.make_optimizer(settings).init(template)),ck.read_bytes())
    durable_bytes(out/"final_policy.msgpack",to_bytes(final))
    final_fit=dict(completed=True,sha256=sha(out/"final_policy.msgpack"),steps=fit["steps"])
    atomic(out/"last_fit.json",final_fit)
    evaluate_adapter(args,protocol,final,settings,None,"oracle","teacher_last",folder,probe,tau,final_fit)


def run_adapters(args,protocol,folder):
    params,settings,tfit=load_teacher(args,folder)
    archive,afit=collect_archive(args,protocol,params,settings,folder,tfit)
    split=split_archive(archive,args.adapter_batch,args.seed)
    atomic(folder/"archive"/"split.json",{k:v.tolist() for k,v in split.items()})
    if args.comparison_samples is not None:
        sample_cap=args.comparison_samples-tfit["sampled_transitions"]
        if sample_cap<1:
            raise ValueError("Teacher consumed all of the pipeline sample budget")
        model,fit=fit_adapter(args,protocol,settings,archive,split,"fm",folder,afit,sample_cap=sample_cap)
        if getattr(args, "defer_evaluation", False):
            calibration(protocol, archive, split, folder / "archive" / "probe.json")
        else:
            _,probe,tau=dummy(settings)
            evaluate_adapter(args,protocol,params,settings,model,"fm","fm_step",folder,probe,tau,fit,mode="step",hold=1)
        atomic(folder/"adapters_complete.json",dict(completed=True,teacher_sha256=tfit["sha256"],
                 archive_sha256=afit["sha256"],steps=tfit["steps"]+afit["steps"],
                 updates=tfit["updates"]+fit["updates"],sampled_transitions=tfit["sampled_transitions"]+fit["sampled_transitions"],
                 validation_steps=tfit["validation_steps"]))
        return
    probe,tau=calibration(protocol,archive,split,folder/"archive"/"probe.json")
    evaluate_adapter(args,protocol,params,settings,None,"mean","mean_reference",folder,probe,tau,tfit,
                     mean=archive["z"][split["train"]].mean(0))
    evaluate_adapter(args,protocol,params,settings,None,"prior_evidence","prior_evidence",folder,probe,tau,tfit,
                     mode="evidence",hold=8)
    failures=[]
    for method in m.ADAPTERS:
        try:
            model,fit=fit_adapter(args,protocol,settings,archive,split,method,folder,afit)
            variants=[(method+"_step","step",1,0.)]
            if method=="rma_event":
                variants.extend([("rma_event_hold8","random",8,0.),
                                 ("rma_noise_evidence","evidence",8,float(np.sqrt(fit["validation"]["mean_mse"])))])
            if method in ("gaussian","fm"):
                variants.extend([(method+"_hold8_random","random",8,0.),(method+"_evidence","evidence",8,0.)])
                if args.task in ("darkpoint","halfcheetah"):
                    variants.append((method+"_evidence_hold1","evidence",1,0.))
            for name,mode,hold,noise in variants:
                try:evaluate_adapter(args,protocol,params,settings,model,method,name,folder,probe,tau,fit,mode=mode,hold=hold,noise=noise)
                except Exception as exc:
                    failures.append(dict(method=name,error=repr(exc)));print(f"FAILED {name}: {exc}",flush=True)
        except Exception as exc:
            failures.append(dict(method=method,error=repr(exc)));print(f"FAILED {method}: {exc}",flush=True)
    if failures:
        atomic(folder/"adapter_failures.json",failures)
        raise RuntimeError(f"{len(failures)} adapter stages failed")
    atomic(folder/"adapters_complete.json",dict(completed=True,teacher_sha256=tfit["sha256"],archive_sha256=afit["sha256"]))


def run_rma_online(args,protocol,folder):
    params,settings,tfit=load_teacher(args,folder)
    out=folder/"models"/"rma_online"
    target_updates=math.ceil(args.adapter_steps/1000000*1264)
    config(out,dict(method="on_policy_raw_z_rma",seed=args.seed,steps=args.adapter_steps,
                    teacher_sha256=tfit["sha256"],batch=args.adapter_batch,target_updates=target_updates,
                    history="complete causal task",minimum_replay=args.adapter_batch*8,
                    no_inherited_replay=True,normalization="fixed public scales, raw-z MSE"))
    fit=complete(out,"model.msgpack")
    if not fit:
        started=perf_counter()
        # Own freshly initialized history regressor, blind rollouts, label
        # privilege only in the subsequent supervised regression.
        model=m.init_adapter(protocol,settings,m.key(args.seed,870),"rma")
        # Identity stats mean the target is raw frozen code, not offline
        # normalization borrowed from an unrelated roll-in policy.
        model["stats"]["norm"]=dict(mu=jnp.zeros(protocol.frame_size),nu=jnp.ones(protocol.frame_size))
        opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(3e-4,weight_decay=1e-5))
        state=opt.init(model["params"]);update=m.adapter_update("rma",opt,args.attention)
        collect=m.adapter_collector(protocol,settings,"rma","step",1,args.nfe)
        prior,probe,tau=dummy(settings)
        progress=dict(round=0,steps=0,slots=0,updates=0,seconds=0.,chunks=[])
        rows=[]
        if (out/"progress.json").exists():
            progress=read(out/"progress.json");ck=out/progress["checkpoint"]
            if sha(ck)!=progress["checkpoint_sha256"]:raise RuntimeError("Changed online RMA checkpoint")
            model,state=from_bytes((model,state),ck.read_bytes())
            for item in progress["chunks"]:
                path=out/item["name"]
                if sha(path)!=item["sha256"]:raise RuntimeError("Changed online RMA replay")
                with np.load(path,allow_pickle=False) as d:rows.append(dict(d))
        inherited=progress["seconds"]
        while progress["steps"]<args.adapter_steps or progress["updates"]<target_updates:
            index=progress["round"]
            if progress["steps"]<args.adapter_steps or not rows:
                designs=protocol.scenarios(args.seed,871,args.archive_worlds,"train",index)
                trace=collect(model,params,*designs,m.key(args.seed,872,index),prior,probe,tau)
                valid=np.asarray(trace.events.valid).T
                row=dict(frames=np.asarray(trace.frames).swapaxes(0,1),evidence=np.asarray(trace.evidence).swapaxes(0,1),
                         valid=valid,z=np.asarray(teacher.encode_context(params,protocol.context(designs[0]),settings)))
                rows.append(row)
                path=out/f"replay-{index:05d}.npz";save_npz(path,row)
                progress["chunks"].append(dict(name=path.name,sha256=sha(path)))
                progress["steps"]+=int(valid.sum());progress["slots"]+=int(valid.size)
                log(out,dict(stage="rollin",steps=progress["steps"],round=index+1,**protocol.score(trace.events,designs[1])))
            n=sum(len(row["z"]) for row in rows)
            wanted=min(target_updates,progress["steps"]*target_updates//args.adapter_steps)
            if progress["steps"]>=args.adapter_steps:wanted=target_updates
            losses=[]
            if n>=args.adapter_batch*8 or progress["steps"]>=args.adapter_steps:
                archive={k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
                while progress["updates"]<wanted:
                    u=progress["updates"]
                    ids=np.random.default_rng([args.seed,873,u]).integers(n,size=args.adapter_batch)
                    model,state,loss=update(model,state,archive["frames"][ids],archive["evidence"][ids],archive["valid"][ids],archive["z"][ids],m.key(args.seed,874,u))
                    loss=float(loss)
                    if not np.isfinite(loss):raise RuntimeError("Nonfinite on-policy RMA")
                    losses.append(loss);progress["updates"]+=1
                del archive
            progress["round"]+=1;progress["seconds"]=inherited+perf_counter()-started
            ck=out/f"learner-{progress['round']:05d}.msgpack";durable_bytes(ck,to_bytes((model,state)))
            old=progress.get("checkpoint")
            progress.update(checkpoint=ck.name,checkpoint_sha256=sha(ck))
            atomic(out/"progress.json",progress)
            if old:(out/old).unlink(missing_ok=True)
            log(out,dict(stage="learning",steps=progress["steps"],updates=progress["updates"],
                         target_updates=target_updates,loss=float(np.mean(losses)) if losses else None))
        fit=save_fit(out,model,"model.msgpack",teacher_sha256=tfit["sha256"],steps=progress["steps"],
                     lane_slots=progress["slots"],updates=progress["updates"],seconds=progress["seconds"])
        # Keep the actual data and final model; bounded to this arm's 1M budget.
    else:model=restored(out/"model.msgpack")
    _,probe,tau=dummy(settings)
    evaluate_adapter(args,protocol,params,settings,model,"rma","rma_online",folder,probe,tau,fit)


def run_scared(args,protocol,folder):
    batch=8 if args.stage=="scared_b8" else 32
    microbatch=args.learner_microbatch
    if microbatch <= 0 or batch % microbatch:
        raise ValueError("SCARED logical batch must be divisible by the learner microbatch")
    if args.learner_reuse_encoding and microbatch != batch:
        raise ValueError("Shared encoding requires the entire logical batch")
    updates=args.scared_updates if batch==32 else args.scared_b8_updates
    sample_cap=args.comparison_samples
    out=folder/args.stage
    milestones = (10000, 25000) if args.stage == "scared_b32_50k" else ()
    attention=args.attention
    settings=learner.Settings(protocol.action,protocol.K,
            reward_multiplier=1. if protocol.velocity else 10.,cost_multiplier=1. if protocol.velocity else .1,
            unused_budget_fraction=10. if protocol.velocity else 1.,reward_factor=reward_factor(protocol.task),
            attention=attention,paper_optimizer=True,skip_inactive_cost_scorer=True,save_critic_matmuls=True)
    recipe = dict(method=args.stage, seed=args.seed, steps=args.scared_steps, updates=updates, batch=batch,
                  microbatch=microbatch, settings=asdict(settings), worlds=args.scared_worlds,
                  public_frame="same public history + causal evidence, no privilege")
    if args.learner_reuse_encoding:
        recipe["reuse_full_batch_embedding"] = True
    if args.scared_lambda_lr != learner.LAMBDA_RATE:
        recipe["dual_learning_rate"] = args.scared_lambda_lr
    if sample_cap is not None:
        recipe.update(updates=None,hard_data_cap=True,sample_cap=sample_cap)
    if args.scared_replay_trials is not None:
        recipe["replay_trials"] = args.scared_replay_trials
    parent_stage = SCARED_PARENT_STAGE.get(args.stage)
    source = None
    source_progress = None
    if parent_stage is not None:
        source = folder / parent_stage
        source_fit = complete(source, "policy.msgpack")
        if source_fit is None:
            raise RuntimeError(f"Missing completed SCARED parent stage {source}")
        parent_recipe = read(source / "config.json")
        if parent_recipe.get("reuse_full_batch_embedding", False) != args.learner_reuse_encoding:
            raise ValueError("SCARED continuation changes shared encoding")
        for field in ("seed", "batch", "microbatch", "settings", "worlds", "public_frame"):
            if recipe[field] != parent_recipe[field]:
                raise ValueError(f"SCARED continuation changes {field}")
        if args.scared_steps < source_fit["steps"] or updates <= source_fit["updates"]:
            raise ValueError("SCARED continuation requires a nondecreasing step budget and more updates")
        recipe["resume_from"] = dict(stage=parent_stage, steps=source_fit["steps"], updates=source_fit["updates"],
                                     policy_sha256=source_fit["sha256"])
    elif args.scared_parent_checkpoint is not None:
        source = args.scared_parent_checkpoint.resolve()
        source_progress = read(source / "checkpoint.json")
        parent_recipe = read(source / "config.json")
        if parent_recipe.get("reuse_full_batch_embedding", False) != args.learner_reuse_encoding:
            raise ValueError("SCARED continuation changes shared encoding")
        for field in ("seed", "batch", "microbatch", "worlds", "public_frame"):
            if recipe[field] != parent_recipe[field]:
                raise ValueError(f"SCARED checkpoint continuation changes {field}")
        parent_settings = learner.Settings(**parent_recipe["settings"])
        if settings != parent_settings:
            raise ValueError("SCARED checkpoint continuation can only change the dual learning rate")
        if (args.scared_steps <= source_progress["steps"]
                or sample_cap <= source_progress["sampled_transitions"]):
            raise ValueError("SCARED checkpoint continuation requires new interactions and replay updates")
        recipe["resume_from"] = dict(
            checkpoint_sha256=sha(source / "checkpoint.json"),
            learner_sha256=sha(source / source_progress["weights"]),
            steps=source_progress["steps"], updates=source_progress["updates"],
            sampled_transitions=source_progress["sampled_transitions"],
        )
    config(out, recipe)
    fit=complete(out,"policy.msgpack")
    collect=m.scared_collector(protocol)
    if not fit:
        started=perf_counter()
        dims=protocol.frame_size+protocol.evidence_size
        state=learner.initial_state(m.key(args.seed,771),dims,protocol.action)
        shape=(protocol.T+1,dims+7)
        # Cap replay memory at approximately 4 GiB, not a fixed huge tensor
        # proportional to the largest Humanoid observation count.
        capacity=args.scared_replay_trials or min(4096,max(128,int(4*1024**3/(np.prod(shape)*4))))
        replay=Replay(capacity,shape,protocol.K)
        rng=np.random.default_rng([args.seed,772])
        progress=dict(weights=None,chunks=[],trials=0,rounds=0,steps=0,updates=0,
                      replay_capacity=capacity,encoder="transformer",context_size=0,
                      lane_slots=0,sampled_transitions=0,seconds=0.)
        if (out/"checkpoint.json").exists():
            state,progress=read_checkpoint(out,state,replay,encoder="transformer")
        elif source is not None:
            state, progress = read_checkpoint(source, state, replay, encoder="transformer")
            provenance = recipe["resume_from"]
            if any(progress[field] != provenance[field] for field in ("steps", "updates")):
                raise RuntimeError("SCARED parent and checkpoint disagree")
            if progress["replay_capacity"] != capacity or int(state["optimizer"].count) != progress["updates"]:
                raise RuntimeError("SCARED parent replay capacity or optimizer count is inconsistent")
            import_replay(source, out, progress)
            weights = progress["weights"]
            durable_bytes(out / weights, (source / weights).read_bytes())
            atomic(out / "checkpoint.json", progress)
            log(out, dict(stage="resumed", steps=progress["steps"], updates=progress["updates"],
                          replay_trials=progress["trials"], source=str(source)))
        if progress["weights"] is not None:
            rng.bit_generator.state=progress["environment_rng"]
        inherited=progress["seconds"]
        training_attention=args.learner_attention or attention
        execution_settings=replace(settings,attention=training_attention)
        update=learner.make_update(execution_settings,microbatch,rematerialize=args.encoder_remat=="on",
                                   dual_learning_rate=args.scared_lambda_lr,matmul_precision=args.learner_matmul_precision,
                                   reuse_full_batch_embedding=args.learner_reuse_encoding)
        log(out,dict(stage="learner_execution",attention=training_attention,encoder_remat=args.encoder_remat,
                     microbatch=microbatch,reuse_full_batch_embedding=args.learner_reuse_encoding,
                     matmul_precision=args.learner_matmul_precision,collection_precision=str(jax.config.jax_default_matmul_precision),
                     updates=progress["updates"],sampled_transitions=progress["sampled_transitions"]))
        while True:
            worlds=collection_worlds(args.scared_worlds,protocol.T,progress["steps"],args.scared_steps,
                                    sample_cap is not None)
            target_met=(progress["updates"]>=updates if sample_cap is None
                        else progress["sampled_transitions"]>=sample_cap)
            if not worlds and target_met:
                break
            frames = budgets = None
            if worlds:
                designs=protocol.scenarios(args.seed,773,worlds,"train",progress["rounds"])
                begin=perf_counter()
                frames,events=collect(state["params"],state["spectral"],state["input_norm"],
                                      *designs,m.key(args.seed,774,progress["rounds"]))
                frames, budgets = np.asarray(frames), np.asarray(designs[1])
                measured=protocol.score(events,budgets)
                replay.extend(frames,budgets)
                progress["trials"]=replay.count;progress["steps"]+=measured["active_steps"];progress["lane_slots"]+=measured["lane_slots"]
                collection_seconds=perf_counter()-begin
                log(out,dict(stage="collected",steps=progress["steps"],updates=progress["updates"],
                             collection_seconds=collection_seconds,**measured))
            if sample_cap is None:
                wanted=(min(updates,progress["steps"] * updates // args.scared_steps)
                        if worlds else min(updates, progress["updates"] + 1024))
                allowance=math.inf
            else:
                has_next=collection_worlds(args.scared_worlds,protocol.T,progress["steps"],args.scared_steps,True)
                if source_progress is None:
                    allowance = sample_cap * progress["steps"] // args.scared_steps
                else:
                    first_steps = source_progress["steps"]
                    first_samples = source_progress["sampled_transitions"]
                    allowance = first_samples + ((sample_cap - first_samples) * (progress["steps"] - first_steps)
                                                 // (args.scared_steps - first_steps))
                if not has_next:
                    allowance = sample_cap
                wanted=math.inf if worlds else progress["updates"]+1024
            begin=perf_counter();info={}
            blocked_by_cap=False
            while progress["updates"]<wanted and progress["sampled_transitions"]<allowance:
                u=progress["updates"]
                frames_sample,budget_sample,count=replay.sample(m.key(args.seed,775,u),batch,with_transition_count=True)
                if progress["sampled_transitions"]+count>allowance:
                    blocked_by_cap=True
                    break
                state,values=update(state,frames_sample,budget_sample,m.key(args.seed,776,u))
                info={k:float(v) for k,v in jax.device_get(values).items()}
                if not np.isfinite(list(info.values())).all():raise RuntimeError("Nonfinite SCARED update")
                progress["updates"]+=1
                progress["sampled_transitions"]+=count
                if progress["updates"] in milestones:
                    checkpoint = out / "milestones" / str(progress["updates"])
                    policy = {name: state[name] for name in ("params", "spectral", "input_norm")}
                    save_fit(checkpoint, policy, "policy.msgpack", steps=progress["steps"],
                             updates=progress["updates"], sampled_transitions=progress["sampled_transitions"])
                if progress["updates"]%128==0:
                    log(out,dict(stage="learning",steps=progress["steps"],updates=progress["updates"],
                                 target_updates=recipe["updates"],sampled_transitions=progress["sampled_transitions"],**info))
            if frames is not None:
                atomic(out/"scenarios"/f"{progress['rounds']:05d}.json",pack_scenario(designs))
                progress["rounds"] += 1
            progress["seconds"]=inherited+perf_counter()-started
            write_checkpoint(out,state,progress,frames,budgets,rng,compress_replay=True)
            log(out,dict(stage="training",steps=progress["steps"],updates=progress["updates"],
                         sampled_transitions=progress["sampled_transitions"],learning_seconds=perf_counter()-begin,**info))
            if not worlds and blocked_by_cap:
                break
        model={n:state[n] for n in ("params","spectral","input_norm")}
        fit=save_fit(out,model,"policy.msgpack",steps=progress["steps"],updates=progress["updates"],
                     lane_slots=progress["lane_slots"],sampled_transitions=progress["sampled_transitions"],seconds=progress["seconds"])
    else:model=restored(out/"policy.msgpack")
    if getattr(args, "defer_evaluation", False):
        return

    def evaluate_checkpoint(name, policy, receipt):
        path = folder / "evaluation" / name / "result.json"
        if path.exists():
            return
        def roll(designs, key):
            _, events = collect(policy["params"], policy["spectral"], policy["input_norm"], *designs, key)
            return events
        spec = dict(name=name, model_sha256=receipt["sha256"], seed=args.eval_seed, worlds=args.eval_worlds,
                    training_steps=receipt["steps"], optimizer_updates=receipt["updates"])
        atomic(path, dict(completed=True, protocol=spec, metrics=evaluation(protocol, roll, args.eval_worlds,args.eval_seed)))

    for step in milestones:
        checkpoint = out / "milestones" / str(step)
        receipt = complete(checkpoint, "policy.msgpack")
        if receipt is None:
            raise RuntimeError(f"Missing SCARED checkpoint at {step} optimizer updates")
        evaluate_checkpoint(f"{args.stage}_at_{step}", restored(checkpoint / "policy.msgpack"), receipt)
    evaluate_checkpoint(args.stage, model, fit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=m.TASKS,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--stage", choices=("teacher", "archive", "adapters", "rma_online", "scared_b32", "scared_b8",
                                      "scared_b32_50k", *SCARED_PARENT_STAGE), required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--episodes",type=int)
    p.add_argument("--horizon",type=int)
    p.add_argument("--teacher-steps",type=int,default=2000000)
    p.add_argument("--adapter-steps",type=int,default=1000000)
    p.add_argument("--scared-steps",type=int,default=3000000)
    p.add_argument("--scared-updates",type=int,default=10000)
    p.add_argument("--scared-b8-updates",type=int,default=99992)
    p.add_argument("--teacher-worlds",type=int,default=128)
    p.add_argument("--archive-worlds",type=int,default=32)
    p.add_argument("--scared-worlds",type=int,default=32)
    p.add_argument("--scared-replay-trials",type=int,
                   help="Replay capacity in complete K-episode trials.")
    p.add_argument("--adapter-epochs",type=int,default=16)
    p.add_argument("--adapter-batch",type=int,default=8)
    p.add_argument("--comparison-samples",type=int,
                   help="Cap non-padding optimizer sample presentations per pipeline, and enforce whole-trial interaction caps.")
    p.add_argument("--scared-parent-checkpoint", type=Path,
                   help="Continue B32 from an immutable checkpoint directory with its config and replay.")
    p.add_argument("--scared-lambda-lr", type=float, default=learner.LAMBDA_RATE,
                   help="Adam learning rate for SCARED's Lagrange multiplier.")
    p.add_argument("--defer-evaluation", action="store_true",
                   help="Publish training receipts and calibration for a later joint evaluation.")
    p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--val-worlds",type=int,default=64)
    p.add_argument("--eval-worlds",type=int,default=64)
    p.add_argument("--eval-seed",type=int,default=EVAL_SEED)
    p.add_argument("--attention",choices=("xla","cudnn"),default="xla")
    p.add_argument("--learner-attention",choices=("xla","xla_block","xla_block256","cudnn"),
                   help="Override attention only for gradient updates. cuDNN uses BF16 Q/K/V.")
    p.add_argument("--learner-microbatch",type=int,default=8,
                   help="Number of histories per SCARED learner microbatch; saved in the training recipe.")
    p.add_argument("--learner-reuse-encoding",action="store_true",
                   help="Compute one shared history embedding for a full-batch SCARED update.")
    p.add_argument("--learner-matmul-precision",choices=("highest","tensorfloat32"),default="highest",
                   help="SCARED learner GEMM precision only. TF32 is an opt-in numerical profile for Ampere or newer.")
    p.add_argument("--encoder-remat",choices=("on","off"),default="on",
                   help="Recompute Transformer activations during backpropagation.")
    p.add_argument("--require-gpu",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.scared_lambda_lr) or args.scared_lambda_lr <= 0:
        p.error("--scared-lambda-lr must be positive and finite")
    if args.scared_parent_checkpoint is not None and (
        args.stage != "scared_b32" or args.comparison_samples is None
    ):
        p.error("--scared-parent-checkpoint requires B32 and a fixed presentation cap")
    if args.defer_evaluation and args.comparison_samples is None:
        p.error("--defer-evaluation requires a fixed-budget comparison")
    if args.scared_replay_trials is not None and args.scared_replay_trials < 1:
        p.error("--scared-replay-trials must be positive")
    if args.stage == "scared_b32_50k" and args.scared_updates != 50000:
        p.error("scared_b32_50k requires --scared-updates 50000")
    args.episodes=args.episodes or (20 if args.task=="darkpoint" else 10)
    args.horizon=args.horizon or (75 if args.task=="darkpoint" else 200)
    if args.comparison_samples is not None:
        if args.stage not in ("teacher","archive","adapters","scared_b32"):
            p.error("The controlled comparison uses Teacher + FM and B32 SCARED")
        if args.teacher_steps < args.horizon or min(args.adapter_steps,args.scared_steps)<args.episodes*args.horizon:
            p.error("Each interaction cap must admit at least one complete rollout")
        if args.comparison_samples < 32*args.episodes*args.horizon:
            p.error("The presentation cap must admit at least one B32 update")
    if args.require_gpu and (jax.default_backend()!="gpu" or len(jax.local_devices())!=1):
        raise RuntimeError("One visible GPU required")
    configure_paper_model();jax.config.update("jax_default_matmul_precision","highest")
    folder=args.run_dir.resolve();folder.mkdir(parents=True,exist_ok=True)
    protocol=m.Protocol(args.task,args.episodes,args.horizon)
    print(f"START {args.task} {args.seed} {args.stage} {jax.devices()[0]} K={protocol.K} H={protocol.H}",flush=True)
    if args.stage=="teacher":run_teacher(args,protocol,folder)
    elif args.stage=="archive":
        params,settings,fit=load_teacher(args,folder)
        collect_archive(args,protocol,params,settings,folder,fit)
    elif args.stage=="adapters":run_adapters(args,protocol,folder)
    elif args.stage=="rma_online":run_rma_online(args,protocol,folder)
    else:run_scared(args,protocol,folder)

if __name__=="__main__":main()
