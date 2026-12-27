"""PPO-Lag refinement under the actual blind posterior and K20 objective.

Only the original actor and reward/cost V copies are optimized. The frozen
Teacher and its actual-code history posterior never change. Cost is one event
for each episode exceeding its own sampled budget, not a new surrogate Q.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import from_bytes,to_bytes
import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import configure_paper_model
from crax_scared_tasks import scenario_fingerprint
from run_crax_native_direct_z import Collector,load_teacher,key,score
from run_crax_native_latent_teacher import permutations,flatten,METRIC_NAMES
from icrl_bench.learners.ppo import native_posterior_ppo as learner
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic,durable_bytes,log,restored,sha

K,H=20,75


def load(path):
    return json.loads(Path(path).read_text())


def evaluate(collector,posterior,params,seed,cohort,worlds,batch):
    start_time=perf_counter()
    a,b,s=collector.task.evaluation_scenarios(seed,worlds,cohort)
    rows=[]
    for start in range(0,worlds,batch):
        sl=slice(start,start+batch)
        rows.append(collector.collect(posterior,params,(a[sl],b[sl],s[sl]),
                    key(seed,101 if cohort=="ID" else 102,start))[:5])
    reward,cost,length,scene=(np.concatenate(v) for v in zip(*(r[:4] for r in rows),strict=True))
    out=score(reward,cost,length,b)
    out.update(seconds=perf_counter()-start_time,scenario_sha256=scenario_fingerprint(scene,b,s),
               evaluation_seed=seed,native_seeds=s.tolist(),cohort=cohort,eval_batch=batch,
               episodes=K,horizon=H,stochastic=True)
    return out


def metrics(result):
    return {k:result[k] for k in ("trial_return","cost","normalized_cost","violation",
                                  "goal_success_rate","safe_success_rate","late_safe_success_rate")}


def rank(result,target):
    # Safety is a prerequisite for declaring a qualified checkpoint.
    # If none qualifies, select on safe-goal rate rather than idle behavior.
    return (result["violation"]<=target and result["goal_success_rate"]>=.3,
            result["safe_success_rate"],-result["violation"],result["trial_return"])


def checkpoint(folder,params,state,progress):
    path=folder/f"learner-{progress['round']:04d}.msgpack"
    durable_bytes(path,to_bytes((params,state)))
    old=progress.get("checkpoint")
    progress.update(checkpoint=path.name,checkpoint_sha256=sha(path))
    atomic(folder/"progress.json",progress)
    if old and old!=path.name:
        (folder/old).unlink(missing_ok=True)


def recover_rollout(collector,posterior,params,scenarios,noise_key,path):
    """Replay an unconsumed *already collected* on-policy archive.

    Reconstruct the exact latent and raw action draws from the still-committed
    policy and deterministic stream. Do not spend the simulator interactions
    again. Refuse recovery if executed action likelihood provenance differs.
    """
    with np.load(path,allow_pickle=False) as data:
        archive={k:data[k] for k in data.files}
    token=archive["token"];valid=archive["valid"];budgets=archive["budgets"]
    np.testing.assert_array_equal(budgets,scenarios[1])
    np.testing.assert_array_equal(archive["native_seeds"],scenarios[2])
    frames,ep,_=adapter.archive_frames(token,valid,budgets,evidence=True)
    B,T=valid.shape
    z=jnp.zeros((B,collector.settings.code_size),jnp.float32)
    cache=net.init_cache(B,T)
    zeros=lambda *shape:np.zeros((T,B,*shape),np.float32)
    batch=teacher.Rollout(zeros(learner.PUBLIC_SIZE),zeros(collector.settings.code_size),
        zeros(2),zeros(),zeros(2),zeros(2),zeros(),zeros(),zeros(),zeros(),
        np.zeros((T,B),bool),np.zeros((T,B),bool))
    r,c,length=np.zeros((B,K)),np.zeros((B,K)),np.zeros((B,K),np.int32)
    last=valid.sum(1)-1
    for t in range(int(last.max())+1):
        active=valid[:,t]
        idx=np.flatnonzero(active)
        x=frames[:,t]
        sk=jax.random.fold_in(jax.random.fold_in(noise_key,1),t)
        ak=jax.random.fold_in(jax.random.fold_in(noise_key,2),t)
        refresh=active if collector.refresh in ("step","episode_noise") else active & (x[:,25]==0.)
        if collector.refresh=="episode_noise":
            base=jax.random.fold_in(noise_key,1)
            sk=jax.vmap(lambda i,e:jax.random.fold_in(jax.random.fold_in(base,i),e))(
                jnp.arange(B),jnp.asarray(ep[:,t]))
        a,raw,lp,mean,ls,vr,vc,p,z,clip,cache=collector.act(
            posterior,params,x,z,cache,np.int32(t),sk,ak,refresh)
        a,raw,lp,mean,ls,vr,vc,p,used_z=map(np.asarray,(a,raw,lp,mean,ls,vr,vc,p,z))
        np.testing.assert_allclose(a[idx],token[idx,t,24:26],atol=2e-5,rtol=1e-5,
                                   err_msg="Recovery does not reproduce executed action")
        for i in idx:
            rem,rew,cost=token[i,t,[23,26,27]]
            e=ep[i,t]
            risk=float(rem>=0. and float(rem)-float(cost)<0.)
            r[i,e]+=rew;c[i,e]+=cost;length[i,e]+=1
            for field,value in zip(batch,(p[i],used_z[i],raw[i],lp[i],mean[i],ls[i],
                        vr[i],vc[i],rew,risk,True,t==last[i]),strict=True):
                field[t,i]=value
    np.testing.assert_array_equal(batch.cost.sum(0),(c>budgets[:,None]).sum(1))
    return r,c,length,archive,batch


def train(args,teacher_params,settings,digest,posterior,adapter_fit):
    folder=args.run_dir
    actor_cfg=replace(settings,gamma=1.,gae_lambda=args.gae_lambda,cost_gae_lambda=args.gae_lambda,
                      clip=.15,entropy_cost=.001,value_cost=.5)
    config=dict(method=args.method,refresh=args.refresh,teacher_sha256=digest,
        adapter_sha256=adapter_fit["adapter_sha256"],seed=args.seed,steps=args.steps,num_envs=args.num_envs,
        actor_lr=args.actor_lr,critic_lr=args.critic_lr,lambda_initial=args.initial_lambda,
        lambda_rate=args.dual_rate,violation_target=args.violation_target,lambda_max=20.,
        ppo_epochs=args.ppo_epochs,minibatch=args.minibatch,warmup_rounds=1,kl_stop=.02,
        objective="Undiscounted K20 actual reward sum; one budget crossing per inner episode",
        gamma=1.,gae_lambda=args.gae_lambda,outer_task_termination=True,student_q=False,
        frozen_posterior=True,teacher_used_as_initialization=True,actor_meta_features=["episode_index","reward_seen","cost_seen"],
        reward_shaping=False,nfe=args.nfe,validation_seed=args.validation_seed,
        validation_worlds=args.validation_worlds,validation_interval=args.validation_interval,
        original_teacher_training_steps=1501409,archive_behavior_steps=1001443,
        archive_guard_forecast_steps=13823,runner_sha256=sha(__file__),model_sha256=sha(learner.__file__))
    if (folder/"config.json").exists() and load(folder/"config.json")!=config:
        raise RuntimeError("Different posterior PPO run settings")
    atomic(folder/"config.json",config)
    if (folder/"fit.json").exists():
        f=load(folder/"fit.json")
        if sha(folder/"policy.msgpack")!=f["policy_sha256"]:
            raise RuntimeError("Changed policy checkpoint")
        return
    params=learner.initialize_from_teacher(teacher_params)
    opt=learner.make_optimizer(params,args.actor_lr,args.critic_lr)
    state=opt.init(params)
    progress=dict(round=0,steps=0,optimizer_updates=0,sampled_transitions=0,multiplier=args.initial_lambda,
                  collect_seconds=0.,learning_seconds=0.,validation_seconds=0.,
                  next_validation=0,best=None,validation=[],rounds=[])
    if (folder/"progress.json").exists():
        progress=load(folder/"progress.json")
        saved=folder/progress["checkpoint"]
        if sha(saved)!=progress["checkpoint_sha256"]:
            raise RuntimeError("Changed full-state checkpoint")
        params,state=jax.device_put(from_bytes((params,state),saved.read_bytes()))
    collect=Collector(args.method,args.nfe,settings,args.refresh,True,True,adapted_actor=True)
    val=Collector(args.method,args.nfe,settings,args.refresh,True,True,adapted_actor=True)
    targets=learner.make_targets(actor_cfg)
    update=learner.make_epoch(actor_cfg,opt)
    audit=learner.make_audit(actor_cfg)
    encode=jax.jit(lambda c:teacher.encode_context(teacher_params,c,settings))
    started=perf_counter()

    def validate():
        tic=perf_counter()
        name=f"validation/policy-{progress['round']:04d}.msgpack"
        path=folder/name
        durable_bytes(path,to_bytes(params))
        out=evaluate(val,posterior,params,args.validation_seed,"ID",args.validation_worlds,args.validation_worlds)
        out["policy_sha256"]=sha(path)
        atomic(path.with_suffix(".json"),out)
        row=dict(round=progress["round"],steps=progress["steps"],file=name,policy_sha256=sha(path),**metrics(out))
        if progress["validation"]:
            prev=load((folder/progress["validation"][0]["file"]).with_suffix(".json"))
            if prev["scenario_sha256"]!=out["scenario_sha256"]:
                raise RuntimeError("Validation map fingerprint changed")
        progress["validation"].append(row)
        if progress["best"] is None or rank(row,args.violation_target)>rank(progress["best"],args.violation_target):
            progress["best"]=row
        progress["validation_seconds"]+=perf_counter()-tic
        progress["next_validation"]=(progress["steps"]//args.validation_interval+1)*args.validation_interval
        log(folder,dict(stage="validation",**row))
        # Release CPU workers while training rollouts are running.
        val.task.close()

    try:
        if progress["best"] is None:
            validate()
            checkpoint(folder,params,state,progress)
        while progress["steps"]<args.steps:
            index=progress["round"]
            rng=np.random.default_rng([args.seed,28900,index])
            scenarios=collect.task.native_scenarios(rng,args.num_envs,"train")
            start=perf_counter()
            path=folder/f"belief-data-{index+1:04d}.npz"
            recovered=path.exists()
            if recovered:
                r,c,l,archive,rollout=recover_rollout(collect,posterior,params,scenarios,key(args.seed,31,index),path)
                log(folder,dict(stage="recovered_rollout",round=index+1,steps=int(rollout.valid.sum())))
            else:
                r,c,l,scene,clip,archive,rollout=collect.collect(posterior,params,scenarios,
                           key(args.seed,31,index),record=True,training=True)
            collection=perf_counter()-start
            count=int(rollout.valid.sum())
            diagnostic=(rollout.context-np.asarray(encode(archive["task_context"]))[None]) / np.asarray(posterior["stats"]["z_std"])
            inferred_error=float(np.mean(np.square(diagnostic)[rollout.valid]))
            # All data for later adapter refitting is retained, not used in
            # this actor-only training perturbation.
            if not recovered:
                temp=path.with_suffix(".pending.npz")
                np.savez_compressed(temp,**archive);temp.replace(path)
            archive_sha=sha(path)
            batch=jax.device_put(rollout)
            adv=targets(batch)
            old_kl,parity=map(float,audit(params,batch))
            if not np.isfinite(parity) or parity>2e-4:
                raise RuntimeError(f"Collection/PPO likelihood mismatch {parity}")
            flat=jax.tree.map(flatten,batch);flat_adv=jax.tree.map(flatten,adv)
            measured=score(r,c,l,scenarios[1])
            multiplier=float(np.clip(progress["multiplier"]+args.dual_rate*(measured["violation"]-args.violation_target),0.,20.))
            warm=index==0
            losses=[];kls=[];sampled=updates=0
            begin=perf_counter()
            for idx,mask in permutations(rollout.valid,args.minibatch,args.ppo_epochs,
                                         np.random.default_rng([args.seed,38900,index])):
                params,state,info=update(params,state,flat,flat_adv,idx,mask,multiplier,warm)
                info=np.asarray(info)
                kl=float(audit(params,batch)[0])
                if not np.isfinite(info).all() or not np.isfinite(kl):
                    raise RuntimeError("Nonfinite posterior PPO epoch")
                if warm and kl>1e-6:
                    raise RuntimeError("Critic warmup changed the actor")
                losses.append(info.tolist());kls.append(kl)
                sampled+=int(mask.sum());updates+=int(mask.any(1).sum())
                if not warm and kl>.02:
                    break
            learning=perf_counter()-begin
            progress["round"]+=1;progress["steps"]+=count
            progress["optimizer_updates"]+=updates;progress["sampled_transitions"]+=sampled
            progress["multiplier"]=multiplier
            progress["collect_seconds"]+=collection;progress["learning_seconds"]+=learning
            row=dict(stage="training",round=progress["round"],steps=progress["steps"],warmup=warm,
                multiplier=multiplier,parity=parity,post_epoch_kl=kls,updates=updates,
                posterior_mse=inferred_error,collect_seconds=collection,learning_seconds=learning,
                archive=path.name,archive_sha256=archive_sha,recovered_rollout=recovered,
                losses=dict(zip(METRIC_NAMES,np.mean(losses,0).tolist(),strict=True)),**metrics(measured))
            progress["rounds"].append(row)
            log(folder,row)
            if progress["steps"]>=progress["next_validation"] or progress["steps"]>=args.steps:
                validate()
            checkpoint(folder,params,state,progress)
        best=progress["best"]
        path=folder/best["file"]
        if sha(path)!=best["policy_sha256"]:
            raise RuntimeError("Validation-selected policy changed")
        durable_bytes(folder/"policy.msgpack",path.read_bytes())
        durable_bytes(folder/"last_policy.msgpack",to_bytes(params))
        atomic(folder/"fit.json",dict(completed=True,teacher_sha256=digest,adapter_sha256=adapter_fit["adapter_sha256"],
            policy_sha256=sha(folder/"policy.msgpack"),new_student_steps=progress["steps"],best=best,
            inherited_logical_steps=2502852,total_logical_steps=2502852+progress["steps"],
            optimizer_updates=progress["optimizer_updates"],sampled_transitions=progress["sampled_transitions"],
            multiplier=progress["multiplier"],collect_seconds=progress["collect_seconds"],
            learning_seconds=progress["learning_seconds"],validation_seconds=progress["validation_seconds"],
            session_seconds=perf_counter()-started))
    finally:
        collect.close();val.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--posterior",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--method",choices=("nominal","fm"),required=True)
    p.add_argument("--refresh",choices=("step","episode","episode_noise"),default="episode")
    p.add_argument("--mode",choices=("train","eval","both"),default="both")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=300000)
    p.add_argument("--num-envs",type=int,default=32)
    p.add_argument("--actor-lr",type=float,default=1e-4)
    p.add_argument("--critic-lr",type=float,default=3e-4)
    p.add_argument("--initial-lambda",type=float,default=1.)
    p.add_argument("--dual-rate",type=float,default=1.)
    p.add_argument("--violation-target",type=float,default=.10)
    p.add_argument("--gae-lambda",type=float,default=.99)
    p.add_argument("--ppo-epochs",type=int,default=4)
    p.add_argument("--minibatch",type=int,default=1024)
    p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--validation-seed",type=int,default=20265100)
    p.add_argument("--validation-worlds",type=int,default=32)
    p.add_argument("--validation-interval",type=int,default=100000)
    p.add_argument("--eval-seed",type=int,default=20265200)
    p.add_argument("--eval-worlds",type=int,default=64)
    p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--eval-cohorts",nargs="+",choices=("ID","OOD"),default=["ID","OOD"])
    args=p.parse_args()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    jax.config.update("jax_default_matmul_precision","highest")
    configure_paper_model()
    tp,settings,digest=load_teacher(args.teacher)
    af=load(args.posterior/"fit.json")
    if af["method"]!=args.method or af["teacher_sha256"]!=digest or not af.get("evidence_memory") or sha(args.posterior/"adapter.msgpack")!=af["adapter_sha256"]:
        raise RuntimeError("Frozen evidence posterior receipt mismatch")
    posterior=restored(args.posterior/"adapter.msgpack")
    if args.mode in ("train","both"):
        train(args,tp,settings,digest,posterior,af)
    if args.mode in ("eval","both"):
        f=load(args.run_dir/"fit.json")
        if f["teacher_sha256"]!=digest or f["adapter_sha256"]!=af["adapter_sha256"] or f["policy_sha256"]!=sha(args.run_dir/"policy.msgpack"):
            raise RuntimeError("Adapted policy/Teacher/posterior digest mismatch")
        params=restored(args.run_dir/"policy.msgpack")
        collector=Collector(args.method,args.nfe,settings,args.refresh,True,True,adapted_actor=True)
        try:
            for cohort in args.eval_cohorts:
                expected=dict(policy_sha256=f["policy_sha256"],teacher_sha256=digest,
                    adapter_sha256=af["adapter_sha256"],method=args.method,refresh=args.refresh,
                    evaluation_seed=args.eval_seed,cohort=cohort,eval_batch=args.eval_batch,
                    episodes=K,horizon=H,stochastic=True)
                path=args.run_dir/f"{cohort.lower()}_results.json"
                if path.exists():
                    prev=load(path)
                    if any(prev.get(k)!=v for k,v in expected.items()) or len(prev["initial_budgets"])!=args.eval_worlds:
                        raise RuntimeError("Existing evaluation uses different policy/protocol")
                    continue
                out=evaluate(collector,posterior,params,args.eval_seed,cohort,args.eval_worlds,args.eval_batch)
                out.update(policy_sha256=f["policy_sha256"],teacher_sha256=digest,
                           adapter_sha256=af["adapter_sha256"],method=args.method,refresh=args.refresh)
                atomic(args.run_dir/f"{cohort.lower()}_results.json",out)
                log(args.run_dir,dict(stage="evaluation_complete",cohort=cohort,**metrics(out),seconds=out["seconds"]))
        finally:
            collector.close()


if __name__=="__main__":
    main()
