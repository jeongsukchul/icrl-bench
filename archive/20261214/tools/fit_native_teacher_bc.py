"""Expert-initialize the true-context Teacher, then continue shared-code PPO-Lag.

Actor/encoder distill only executed, budget-feasible goal trajectories on
fresh training layouts. No prior or guard is used by the learned Teacher.
Both V heads receive a short on-policy frozen-actor warmup before PPO.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

import run_crax_native_latent_teacher as runner
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha


def dataset(folder):
    manifest=runner.load(folder/"manifest.json")
    if not manifest["completed"]:
        raise RuntimeError("Expert demonstration collection is not complete")
    x={k:[] for k in ("public","context","action","task_index","validation","accepted")}
    count=0
    for row in manifest["chunks"]:
        p=folder/row["file"]
        if sha(p)!=row["sha256"]:
            raise RuntimeError("Expert demonstration digest mismatch")
        with np.load(p,allow_pickle=False) as a:
            count+=len(a["public"])
            if (not np.isin(a["reward"],(0.,1.)).all()
                    or np.any((a["reward"]>0.)&~a["ended"])):
                raise RuntimeError("Native demonstration goal/terminal convention differs")
            if not np.isfinite(a["action"]).all() or np.any(np.abs(a["action"])>1.00001):
                raise RuntimeError("Invalid executed expert action in dataset")
            for k in x:x[k].append(a[k])
    x={k:np.concatenate(v) for k,v in x.items()}
    if count!=manifest["executed_steps"]:
        raise RuntimeError("Expert executed data accounting mismatch")
    train=x["accepted"]&~x["validation"]; val=x["accepted"]&x["validation"]
    if (train.sum()!=manifest["accepted_train_rows"] or val.sum()!=manifest["accepted_validation_rows"]
            or np.intersect1d(x["task_index"][train],x["task_index"][val]).size):
        raise RuntimeError("Invalid whole-task expert validation split")
    if not train.any() or not val.any():
        raise RuntimeError("No accepted expert training or validation data")
    return (tuple(jnp.asarray(x[k][train]) for k in ("public","context","action")),
            tuple(jnp.asarray(x[k][val]) for k in ("public","context","action")),manifest)


def actor_params(params):
    return {k:v for k,v in params.items() if k in ("actor","encoder")}


def critic_params(params):
    return {k:v for k,v in params.items() if k in ("reward_value","cost_value")}


def action_error(params, arrays, settings):
    o,c,a=arrays
    z=model.encode_context(params,c,settings)
    mean,_=model.action_from_code(params,o,z,settings)
    err=jnp.tanh(mean)-a
    return jnp.mean(jnp.square(err),-1),jnp.mean(jnp.abs(err),-1)


def minibatches(n,size,rng):
    count=((n+size-1)//size)*size
    idx=np.zeros(count,np.int32);idx[:n]=rng.permutation(n)
    return idx.reshape(-1,size),(np.arange(count)<n).reshape(-1,size)


def make_bc_epoch(settings,optimizer):
    def loss(params,arrays,mask):
        o,c,a=arrays
        # Keep exact executed commands in the archive and reported MAE. For
        # the supervised loss only, avoid demanding infinite pre-tanh means
        # for expert commands exactly at +/-1.
        mse,_=action_error(params,(o,c,jnp.clip(a,-.995,.995)),settings)
        _,mae=action_error(params,arrays,settings)
        return model.masked_mean(mse,mask),model.masked_mean(mae,mask)

    @jax.jit
    def epoch(params,state,arrays,indices,masks):
        def one(carry,item):
            p,s=carry;idx,mask=item
            data=tuple(x[idx] for x in arrays)
            (v,mae),g=jax.value_and_grad(loss,has_aux=True)(p,data,mask)
            change,s=optimizer.update(g,s,p)
            return (optax.apply_updates(p,change),s),(v,mae)
        (params,state),info=jax.lax.scan(one,(params,state),(indices,masks))
        return params,state,jax.tree.map(jnp.mean,info)
    return epoch


def ppo_args(args,folder):
    return SimpleNamespace(run_dir=folder,seed=args.seed,num_envs=args.num_envs,
        episodes_per_task=4,horizon=75,minibatch_size=256,ppo_epochs=4,cost_objective="normalized",
        cost_target=args.cost_target,initial_lambda=.2,dual_rate=args.dual_rate,lambda_max=10.,
        shaping=1.,target_kl=.03,public_reset="released",validation_worlds=args.validation_worlds,
        validation_episodes=2,validation_interval=100000,
        eval_worlds=args.eval_worlds,eval_batch=args.eval_batch,eval_episodes=args.eval_episodes,
        eval_seed=runner.EVAL_SEED,stochastic_eval=False,swap_eval=False)


def bc_fit(args,settings,train,val,base):
    folder=args.run_dir/"bc";folder.mkdir(parents=True,exist_ok=True)
    optimizer=optax.chain(optax.clip_by_global_norm(.5),optax.adam(args.bc_learning_rate))
    params=actor_params(base);state=optimizer.init(params)
    progress=dict(epoch=0,updates=0,validation=[],best=None,learning_seconds=0.,validation_seconds=0.)
    receipt=folder/"training.json"
    if receipt.exists():
        progress=runner.load(receipt)
        p=folder/progress["checkpoint"]
        if sha(p)!=progress["checkpoint_sha256"]:
            raise RuntimeError("BC optimizer checkpoint mismatch")
        params,state=jax.device_put(from_bytes((params,state),p.read_bytes()))
    step=make_bc_epoch(settings,optimizer)
    metric=jax.jit(lambda p,a:jax.tree.map(jnp.mean,action_error(p,a,settings)))
    collector=runner.Collector(2,75,settings,public_reset="released")
    n=len(train[0])
    def validate():
        begin=perf_counter()
        all_params=dict(base,**params)
        payload=to_bytes(all_params);digest=hashlib.sha256(payload).hexdigest()
        path=folder/f"validation/policy-{progress['epoch']:04d}-{digest[:16]}.msgpack"
        if not path.exists():durable_bytes(path,payload)
        elif sha(path)!=digest:raise RuntimeError("BC validation policy hash mismatch")
        v=runner.evaluate(collector,all_params,seed=runner.VALIDATION_SEED,cohort="ID",
            worlds=args.validation_worlds,batch=min(16,args.validation_worlds),policy_hash=digest,
            output=path.with_suffix(".json"))
        mse,mae=map(float,metric(params,val))
        row=dict(epoch=progress["epoch"],updates=progress["updates"],demo_val_mse=mse,demo_val_mae=mae,
                 file=str(path.relative_to(folder)),policy_sha256=digest,**runner.select_metrics(v))
        progress["validation"].append(row)
        if progress["best"] is None or runner.rank_validation(row)>runner.rank_validation(progress["best"]):
            progress["best"]=row
        progress["validation_seconds"]+=perf_counter()-begin
        log(folder,dict(stage="bc_validation",**row))
    def save():
        name=f"bc-state-{progress['epoch']:04d}.msgpack";p=folder/name
        durable_bytes(p,to_bytes((params,state)))
        previous=progress.get("checkpoint")
        progress.update(checkpoint=name,checkpoint_sha256=sha(p));atomic(receipt,progress)
        if previous and previous!=name:(folder/previous).unlink(missing_ok=True)
    try:
        if not progress["validation"]:validate();save()
        for e in range(progress["epoch"]+1,args.bc_epochs+1):
            start=perf_counter()
            ids,mask=minibatches(n,args.bc_batch_size,np.random.default_rng([args.seed,7100,e]))
            params,state,loss=step(params,state,train,ids,mask)
            mse,mae=map(float,loss)
            if not np.isfinite(mse+mae):raise RuntimeError("Nonfinite BC objective")
            progress["epoch"]=e;progress["updates"]+=len(ids)
            progress["learning_seconds"]+=perf_counter()-start
            vmse,vmae=map(float,metric(params,val))
            log(folder,dict(stage="bc_training",epoch=e,updates=progress["updates"],
                            train_mse=mse,train_mae=mae,demo_val_mse=vmse,demo_val_mae=vmae))
            if e%args.bc_validate_every==0 or e==args.bc_epochs:validate()
            save()
        best=progress["best"]
        p=folder/best["file"]
        if sha(p)!=best["policy_sha256"]:raise RuntimeError("BC selected policy changed")
        selected=restored(p)
        atomic(folder/"fit.json",dict(completed=True,selected=best,updates=progress["updates"],
            learning_seconds=progress["learning_seconds"],validation_seconds=progress["validation_seconds"]))
        return selected,progress
    finally:
        collector.close()


def warm_critics(args,settings,params,*,cost_objective="normalized"):
    """New on-policy complete episodes, actor and shared E frozen exactly."""
    folder=args.run_dir/"critic_warmup";folder.mkdir(exist_ok=True)
    fixed=actor_params(params);values=critic_params(params)
    actor_digest=hashlib.sha256(to_bytes(fixed)).hexdigest()
    optimizer=optax.chain(optax.clip_by_global_norm(.5),optax.adam(3e-4));state=optimizer.init(values)
    progress=dict(round=0,steps=0,updates=0,tasks=0,collect_seconds=0.,learning_seconds=0.,rounds=[],
                  actor_sha256=actor_digest,cost_objective=cost_objective)
    receipt=folder/"training.json"
    if receipt.exists():
        progress=runner.load(receipt)
        if (progress["actor_sha256"]!=actor_digest
                or progress.get("cost_objective","normalized")!=cost_objective):
            raise RuntimeError("Critic warmup actor or cost target changed")
        p=folder/progress["checkpoint"]
        if sha(p)!=progress["checkpoint_sha256"]:raise RuntimeError("Warmup checkpoint mismatch")
        values,state=jax.device_put(from_bytes((values,state),p.read_bytes()))
    collector=runner.Collector(4,75,settings,public_reset="released")
    mc=model.make_targets(replace(settings,gae_lambda=1.,cost_gae_lambda=1.))

    @jax.jit
    def step(values,state,public,context,rt,ct):
        def loss(v):
            z=jax.lax.stop_gradient(model.encode_context(fixed,context,settings))
            vr,vc=model.values_from_code(v,public,z,settings)
            return .5*jnp.mean(jnp.square(rt-vr)+jnp.square(ct-vc))
        l,g=jax.value_and_grad(loss)(values)
        change,state=optimizer.update(g,state,values)
        return optax.apply_updates(values,change),state,l
    try:
        for i in range(progress["round"]+1,args.critic_warmup_rounds+1):
            begin=perf_counter()
            scenarios=collector.task.native_scenarios(np.random.default_rng([args.seed,7200,i]),args.num_envs,"train")
            batch,r,c,length,_,_=collector.collect(dict(fixed,**values),scenarios,runner.key(args.seed,7210,i),
                training=True,shaping=1.,cost_objective=cost_objective)
            if cost_objective=="crossing":
                # Complete native episode cost and the critic's one-time
                # crossing labels must represent precisely the same event.
                expected=int((c>scenarios[1][:,None]).sum())
                observed=int(batch.cost[batch.valid].sum())
                if observed!=expected:
                    raise RuntimeError(f"Crossing cost/empirical violation mismatch: {observed} != {expected}")
            progress["collect_seconds"]+=perf_counter()-begin
            begin=perf_counter()
            target=mc(jax.device_put(batch))
            valid=np.flatnonzero(batch.valid.ravel())
            arrays=(runner.flatten(batch.public),runner.flatten(batch.context),
                    runner.flatten(target.reward_target),runner.flatten(target.cost_target))
            rng=np.random.default_rng([args.seed,7220,i]);losses=[]
            for _ in range(4):
                ids=rng.permutation(valid)
                for start in range(0,len(ids),256):
                    ix=ids[start:start+256]
                    values,state,l=step(values,state,*(x[ix] for x in arrays))
                    losses.append(float(l))
            if not np.isfinite(losses).all():raise RuntimeError("Nonfinite critic warmup")
            progress["learning_seconds"]+=perf_counter()-begin
            progress.update(round=i,steps=progress["steps"]+len(valid),updates=progress["updates"]+len(losses),
                            tasks=progress["tasks"]+args.num_envs)
            row=dict(stage="critic_warmup",round=i,steps=progress["steps"],updates=progress["updates"],
                     critic_loss=float(np.mean(losses)),**runner.select_metrics(runner.score(r,c,length,scenarios[1])))
            progress["rounds"].append(row);log(folder,row)
            name=f"warm-state-{i:04d}.msgpack";p=folder/name
            durable_bytes(p,to_bytes((values,state)))
            previous=progress.get("checkpoint")
            progress.update(checkpoint=name,checkpoint_sha256=sha(p));atomic(receipt,progress)
            if previous and previous!=name:(folder/previous).unlink(missing_ok=True)
        result=dict(fixed,**values)
        if hashlib.sha256(to_bytes(actor_params(result))).hexdigest()!=actor_digest:
            raise RuntimeError("Critic warmup changed the teacher actor/encoder")
        return result,progress
    finally:
        collector.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--context-mode",choices=("latent","raw"),default="latent")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--latent-dim",type=int,default=32)
    p.add_argument("--width",type=int,default=128);p.add_argument("--num-envs",type=int,default=32)
    p.add_argument("--bc-epochs",type=int,default=80);p.add_argument("--bc-batch-size",type=int,default=1024)
    p.add_argument("--bc-learning-rate",type=float,default=3e-4);p.add_argument("--bc-validate-every",type=int,default=10)
    p.add_argument("--critic-warmup-rounds",type=int,default=5)
    p.add_argument("--learning-rate",type=float,default=1e-4);p.add_argument("--init-log-std",type=float,default=-1.5)
    p.add_argument("--cost-target",type=float,default=.25);p.add_argument("--dual-rate",type=float,default=.1)
    p.add_argument("--validation-worlds",type=int,default=64);p.add_argument("--eval-worlds",type=int,default=100)
    p.add_argument("--eval-batch",type=int,default=20);p.add_argument("--eval-episodes",type=int,default=20)
    p.add_argument("--steps",type=int,default=1000000);p.add_argument("--source-only",action="store_true")
    args=p.parse_args()
    if min(args.bc_epochs,args.bc_batch_size,args.bc_validate_every,args.validation_worlds,args.steps,
           args.num_envs,args.eval_worlds,args.eval_batch,args.eval_episodes)<1 or args.critic_warmup_rounds<0:
        p.error("Invalid BC/teacher training budget")
    args.run_dir=args.run_dir.resolve();args.run_dir.mkdir(parents=True,exist_ok=True)
    settings=model.Settings(context_mode=args.context_mode,latent_dim=args.latent_dim,width=args.width,
                            learning_rate=args.learning_rate,init_log_std=args.init_log_std)
    source=args.run_dir/"warmstart";source.mkdir(exist_ok=True)
    train,val,manifest=dataset(args.dataset)
    spec=dict(settings=vars(settings),dataset_sha256=sha(args.dataset/"manifest.json"),
        dataset_executed_steps=manifest["executed_steps"],arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    receipt=args.run_dir/"config.json"
    if receipt.exists() and runner.load(receipt)!=spec:raise RuntimeError("BC experiment settings changed")
    if not receipt.exists():atomic(receipt,spec)
    if not (source/"fit.json").exists():
        started=perf_counter()
        base=model.initialize(runner.key(args.seed,7101),settings)
        params,bc=bc_fit(args,settings,train,val,base)
        params,warm=warm_critics(args,settings,params)
        pargs=ppo_args(args,source)
        cfg=dict(learning=runner.learner_config(pargs,settings),
                 target_steps=manifest["executed_steps"]+warm["steps"],
                 model_sha256=sha(Path(model.__file__)),runner_sha256=sha(Path(runner.__file__)))
        atomic(source/"config.json",cfg)
        # Evaluate the exact full actor+critic bundle after the value-only
        # warmup. This is the validation-selected source for PPO, not a
        # test-selected checkpoint.
        payload=to_bytes(params);digest=hashlib.sha256(payload).hexdigest()
        path=source/f"validation/policy-000000-{digest[:16]}.msgpack"
        if not path.exists():durable_bytes(path,payload)
        elif sha(path)!=digest:raise RuntimeError("Warmstart validation policy changed")
        collector=runner.Collector(2,75,settings,public_reset="released")
        val_start=perf_counter()
        try:
            v=runner.evaluate(collector,params,seed=runner.VALIDATION_SEED,cohort="ID",worlds=args.validation_worlds,
                batch=min(16,args.validation_worlds),policy_hash=digest,output=path.with_suffix(".json"))
        finally:collector.close()
        total=cfg["target_steps"]
        best=dict(round=0,steps=total,file=str(path.relative_to(source)),policy_sha256=digest,
                  **runner.select_metrics(v),scenario_sha256=v["scenario_sha256"])
        progress=dict(round=0,steps=total,optimizer_updates=0,sampled_transitions=0,
            tasks=manifest["completed_tasks"]+warm["tasks"],multiplier=.2,best=best,validation=[best],rounds=[],
            collect_seconds=manifest["seconds"]+warm["collect_seconds"],
            learning_seconds=bc["learning_seconds"]+warm["learning_seconds"],
            validation_seconds=bc["validation_seconds"]+perf_counter()-val_start,
            next_validation=(total//100000+1)*100000,
            expert_data_steps=manifest["executed_steps"],expert_guard_forecast_steps=manifest["guard_forecast_steps"],
            expert_dataset_sha256=spec["dataset_sha256"],bc_updates=bc["updates"],critic_warmup_steps=warm["steps"],
            critic_warmup_updates=warm["updates"])
        optstate=model.make_optimizer(settings).init(params)
        runner.checkpoint(source,params,optstate,progress)
        durable_bytes(source/"policy.msgpack",path.read_bytes())
        durable_bytes(source/"last_policy.msgpack",path.read_bytes())
        atomic(source/"fit.json",dict(completed=True,total_steps=total,tasks=progress["tasks"],optimizer_updates=0,
            sample_reuse=0.,multiplier=.2,best=best,policy_sha256=digest,final_policy_sha256=digest,
            checkpoint=progress["checkpoint"],checkpoint_sha256=progress["checkpoint_sha256"],
            collect_seconds=progress["collect_seconds"],learning_seconds=progress["learning_seconds"],
            validation_seconds=progress["validation_seconds"],seconds=perf_counter()-started,
            device=jax.devices()[0].device_kind,expert_initialized=True,expert_data_steps=progress["expert_data_steps"],
            critic_warmup_steps=warm["steps"],bc_updates=bc["updates"],guard_forecast_steps=manifest["guard_forecast_steps"]))
    pargs=ppo_args(args,source)
    if not (source/"result.json").exists():
        runner.run_evaluation(pargs,settings)
    if args.source_only:return
    command=[sys.executable,"-u",str(Path(runner.__file__)),"--run-dir",str(args.run_dir/f"steps_{args.steps:09d}"),
        "--source",str(source),"--seed",str(args.seed),"--context-mode",args.context_mode,
        "--latent-dim",str(args.latent_dim),"--width",str(args.width),"--steps",str(args.steps),
        "--num-envs",str(args.num_envs),"--episodes-per-task","4","--horizon","75","--minibatch-size","256",
        "--ppo-epochs","4","--learning-rate",str(args.learning_rate),"--init-log-std",str(args.init_log_std),
        "--entropy","0.001","--cost-objective","normalized","--initial-lambda","0.2",
        "--cost-target",str(args.cost_target),"--dual-rate",str(args.dual_rate),"--lambda-max","10.0",
        "--target-kl","0.03","--shaping","1.0","--public-reset","released",
        "--validation-worlds",str(args.validation_worlds),"--validation-episodes","2","--validation-interval","100000",
        "--eval-worlds",str(args.eval_worlds),"--eval-batch",str(args.eval_batch),"--eval-episodes",str(args.eval_episodes),
        "--swap-eval"]
    atomic(args.run_dir/"ppo_command.json",dict(command=command))
    subprocess.run(command,check=True)


if __name__=="__main__":
    main()
