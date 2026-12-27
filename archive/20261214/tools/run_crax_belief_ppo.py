"""Safe ASTEROID and full-trial asymmetric explicit-history PPO-Lag on native Point."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from crax_belief_point import PointBeliefCollector
from crax_native_point import configure_paper_model
from flax.serialization import from_bytes, msgpack_restore, to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.context.estimators import belief_flow
from icrl_bench.envs.crax.scenarios import scenario_fingerprint
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.imitation import point_predictive as embedding
from icrl_bench.learners.ppo import belief_ppo as ppo
from icrl_bench.pipelines.dark_learning import episode_totals

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/"runs/CRAX_ICRL_ablation_20261201"
TEACHER=PREVIOUS/"safe_privileged_teacher"
EVAL_SEED=20261126
VALIDATION_SEED=20261500
CURRICULUM=(0,1,2,4,8,12,19)


def key(seed,stream,index=0):
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed),stream),index)


def teacher_spec():
    selection=json.loads((TEACHER/"selection.json").read_text())
    selected=selection["selected"]
    folder=TEACHER/selected["candidate"]
    weight=folder/"policy.msgpack"
    if sha(weight)!=selected["policy_sha256"] or not selection["completed"]:
        raise RuntimeError("Safe privileged Teacher checkpoint is not verified")
    raw=msgpack_restore(weight.read_bytes())["policy"]["params"]
    config=json.loads((folder/"config.json").read_text())
    weights=dict(raw,_residual_limit=config.get("residual_limit",1.2))
    return (config["prior"],weights,selected["guard_mode"] if selected["guarded"] else False),selected


def logical_steps(counts):
    return counts.get("student_steps",0)+counts.get("teacher_steps",0)


def counts_sum(rows):
    names=("student_steps","teacher_steps","teacher_labels","teacher_attempts","teacher_safe_success",
           "teacher_violations","guard_forecast_steps","guard_interventions")
    return {name:sum(int(row.get(name,0)) for row in rows) for name in names}


def serialize_trial(roll):
    t=roll.trial
    return to_bytes(dict(student=t.student._asdict(),teacher=t.teacher._asdict() if t.teacher is not None else None,
                         token=t.token,block=t.block,task_context=roll.task_context))


def restore_trial(path):
    arr=msgpack_restore(path.read_bytes())
    return icrl.Trial(icrl.Step(**arr["student"]),icrl.Step(**arr["teacher"]),arr["token"],arr["block"])


def episode_metrics(roll,episodes):
    own=roll.trial.student
    r,c=map(np.asarray,episode_totals(own,episodes))
    violation=c>roll.initial_budget[:,None]
    norm=c/roll.initial_budget[:,None]
    success=r>0
    any_goal=success.any(axis=1)
    first=np.where(any_goal,success.argmax(axis=1)+1,0)
    return dict(trial_return=float(r.sum(1).mean()),cost=float(c.mean()),violation=float(violation.mean()),
                normalized_cost=float(norm.mean()),trial_violation=float(violation.any(1).mean()),
                reward_per_episode=r.mean(0).tolist(),cost_per_episode=c.mean(0).tolist(),
                normalized_cost_per_episode=norm.mean(0).tolist(),violation_per_episode=violation.mean(0).tolist(),
                goal_found_rate=float(any_goal.mean()),first_goal_episode_mean=float(first[any_goal].mean()) if any_goal.any() else None,
                active_steps=int(own.valid.sum()),worlds=len(r))


def save_config(folder,args,extra):
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/"config.json"
    values={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!="run_dir"}
    for optional in ("record_belief_data","trust_region","cost_gae_lambda","policy_lr","posterior",
                     "evaluation_output","ablate_belief","eval_seed"):
        if values.get(optional) is None or values.get(optional) is False:
            values.pop(optional,None)
    if not values.get("critic_warmup_worlds",0):
        values.pop("critic_warmup_worlds",None)
        values.pop("critic_warmup_epochs",None)
    values.update(extra)
    if p.exists() and json.loads(p.read_text())!=values:
        raise ValueError("Run settings changed; use a new result directory")
    atomic(p,values)


def finish(folder,model,progress,started):
    weights=folder/"policy.msgpack"
    durable_bytes(weights,to_bytes(model))
    receipt=dict(completed=True,policy_sha256=sha(weights),**progress,
                 device=jax.devices()[0].device_kind,seconds=perf_counter()-started)
    atomic(folder/"fit.json",receipt)
    return receipt


def verified_model(folder):
    p=folder/"policy.msgpack"
    fit=json.loads((folder/"fit.json").read_text())
    if not fit.get("completed", True) or fit["policy_sha256"]!=sha(p):
        raise ValueError("Requested warm start has no valid fit receipt")
    return restored(p),fit


def bc_fit(args,collector):
    folder=args.run_dir
    teacher,teacher_receipt=teacher_spec()
    save_config(folder,args,dict(method="safe_asteroid",fresh_student_contexts=True,
                                 teacher_sha256=teacher_receipt["policy_sha256"],teacher_guard=teacher_receipt["guard_mode"]))
    if (folder/"fit.json").exists():
        verified_model(folder)
        return
    started=perf_counter()
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(args.learning_rate,b2=.99))
    update=embedding.make_update(optimizer,False,True)
    rows=[]
    data=[]
    inherited=counts_sum([])
    model=embedding.initialize(args.seed,False,True)
    state=optimizer.init(model["params"])
    warm=args.warmstart
    if warm:
        model,origin=verified_model(warm)
        inherited=counts_sum([origin])
        # Resume the optimizer and replay from the preceding fresh-context curriculum.
        checkpoint=warm/origin["checkpoint"]
        if sha(checkpoint)!=origin["checkpoint_sha256"]:
            raise RuntimeError("ASTEROID warm start optimizer state changed")
        model,state=jax.device_put(from_bytes((model,optimizer.init(model["params"])),checkpoint.read_bytes()))
        for row in origin["rounds"]:
            path=Path(row["replay_path"])
            if sha(path)!=row["replay_sha256"]:
                raise RuntimeError("ASTEROID prior replay changed")
            data.append(embedding.prepare(restore_trial(path)))
        rows=list(origin["rounds"])
    status=folder/"training.json"
    if status.exists():
        progress=json.loads(status.read_text())
        rows=progress["rounds"]
        data=[embedding.prepare(restore_trial(Path(row["replay_path"]))) for row in rows]
        if sha(folder/progress["checkpoint"])!=progress["checkpoint_sha256"]:
            raise RuntimeError("ASTEROID checkpoint changed")
        model,state=jax.device_put(from_bytes((model,state),(folder/progress["checkpoint"]).read_bytes()))
    curriculum=tuple(x for x in CURRICULUM if x<args.episodes)
    if curriculum[-1]!=args.episodes-1:
        curriculum=(*curriculum,args.episodes-1)
    while len(rows)<len(curriculum) or (args.mode=="asteroid" and logical_steps(counts_sum(rows))<args.steps):
        index=len(rows)
        contexts=curriculum[min(index,len(curriculum)-1)]
        rng=np.random.default_rng([args.seed,400+index])
        layouts,budgets,seeds=collector.task.native_scenarios(rng,args.num_envs,"train")
        begin=perf_counter()
        rollout=collector.collect(model,layouts,budgets,seeds,key(args.seed,500,index),contexts=contexts,teacher=teacher)
        counts=rollout.counts
        if not counts["teacher_labels"] and not data:
            raise RuntimeError("Initial Teacher curriculum contains no feasible labels")
        batch=embedding.prepare(rollout.trial)
        path=(folder/f"replay-{index+1:02d}.msgpack").resolve()
        durable_bytes(path,serialize_trial(rollout))
        data.append(batch)
        packed=jax.tree.map(lambda *parts:np.concatenate(parts,axis=0),*data)
        norm,scales=embedding.describe(packed)
        model=dict(model,norm=jax.device_put(norm))
        valid=packed.own.valid|packed.teacher.valid
        last=int(np.flatnonzero(valid.any(0))[-1])+1
        length=min(valid.shape[1],1<<(last-1).bit_length())
        device=jax.device_put(jax.tree.map(lambda a:a[:,:length],packed))
        sampler=np.random.default_rng([args.seed,600+index])
        for _ in range(args.bc_updates):
            ids=sampler.integers(0,len(valid),size=embedding.BATCH_SIZE)
            model,state,info=update(model,state,jax.tree.map(lambda a:a[ids],device),scales)
        losses={n:float(v) for n,v in jax.device_get(info).items()}
        if not all(np.isfinite(v) for v in losses.values()):
            raise RuntimeError("Nonfinite Safe ASTEROID update")
        row=dict(round=index+1,contexts=contexts,**counts,replay_path=str(path),replay_sha256=sha(path),
                 updates=args.bc_updates,losses=losses,seconds=perf_counter()-begin)
        rows.append(row)
        name=f"learner-{index+1:02d}.msgpack"
        durable_bytes(folder/name,to_bytes((model,state)))
        old=json.loads(status.read_text()).get("checkpoint") if status.exists() else None
        progress=dict(rounds=rows,checkpoint=name,checkpoint_sha256=sha(folder/name),**counts_sum(rows))
        atomic(status,progress)
        if old and old!=name:
            (folder/old).unlink(missing_ok=True)
        log(folder,dict(stage="asteroid",**row,total_logical_steps=logical_steps(progress),
                        total_guard_forecasts=progress["guard_forecast_steps"]))
    finish(folder,model,progress,started)


def explained_variance(target,prediction):
    return float(1.-np.var(target-prediction)/max(float(np.var(target)),1e-8))


def warm_critics(args,collector,model):
    """Fit only the two V networks on separate, fresh Student trials.

    These transitions count toward the training budget; no expert states
    or subsequent actor-training trajectories are used as fitting targets.
    """
    folder=args.run_dir
    receipt=folder/"critic_warmup.json"
    weights=folder/"critic_warmup.msgpack"
    if receipt.exists():
        info=json.loads(receipt.read_text())
        if sha(weights)!=info["checkpoint_sha256"]:
            raise RuntimeError("Critic warmup checkpoint digest mismatch")
        return restored(weights),info
    begin=perf_counter()
    data=[]
    steps=0
    encode=ppo.make_critic_data(args.episodes,not args.symmetric,args.cost_objective)
    for start in range(0,args.critic_warmup_worlds,args.num_envs):
        n=min(args.num_envs,args.critic_warmup_worlds-start)
        rng=np.random.default_rng([args.seed,20100+start])
        layouts,budgets,seeds=collector.task.native_scenarios(rng,n,"train")
        roll=collector.collect(model,layouts,budgets,seeds,key(args.seed,20101,start))
        batch=ppo.prepare(roll,args.episodes)
        for i in range(0,n,args.minibatch_trials):
            data.append(jax.device_get(encode(model,jax.tree.map(lambda x:x[i:i+args.minibatch_trials],batch))))
        steps+=roll.counts["student_steps"]
        log(folder,dict(stage="critic_warmup_collection",worlds_completed=start+n,student_steps=steps))
    packed=jax.tree.map(lambda *parts:np.concatenate(parts,axis=0),*data)
    rng=np.random.default_rng([args.seed,20199])
    order=rng.permutation(len(packed.valid))
    n_val=max(2,len(order)//5)
    test_ids,train_ids=order[:n_val],order[n_val:]
    train=jax.device_put(jax.tree.map(lambda x:x[train_ids],packed))
    validation=jax.device_put(jax.tree.map(lambda x:x[test_ids],packed))
    rscale=np.float32(max(packed.reward_return[train_ids][packed.valid[train_ids]].std(),1.))
    cscale=np.maximum(packed.cost_return[train_ids][packed.valid[train_ids]].std(0),.5).astype(np.float32)
    params={name:model["params"][name] for name in ("reward_value","cost_value")}
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(args.learning_rate,b2=.99))
    optimizer_state=optimizer.init(params)
    step=ppo.make_critic_step(optimizer,args.episodes)
    predict=jax.jit(lambda p,x:ppo.critic_prediction(p,x,args.episodes))
    def score(p):
        r,c=map(np.asarray,predict(p,validation))
        rt,ct,valid,mask=map(np.asarray,(validation.reward_return,validation.cost_return,validation.valid,validation.cost_mask))
        return dict(reward_ev=explained_variance(rt[valid],r[valid]),
                    cost_ev=explained_variance(ct[mask],c[mask]),
                    total_future_cost_ev=explained_variance(ct.sum(-1)[valid],c.sum(-1)[valid]))
    before=score(params)
    best=dict(before,epoch=0)
    best_params=params
    trace=[best]
    for epoch in range(args.critic_warmup_epochs):
        order=rng.permutation(len(train.valid))
        for i in range(0,len(order),args.minibatch_trials):
            ids=order[i:i+args.minibatch_trials]
            params,optimizer_state,_=step(params,optimizer_state,jax.tree.map(lambda x:x[ids],train),rscale,cscale)
        if (epoch+1)%4==0 or epoch+1==args.critic_warmup_epochs:
            metrics=dict(score(params),epoch=epoch+1)
            trace.append(metrics)
            log(folder,dict(stage="critic_warmup_validation",**metrics))
            if (metrics["reward_ev"]+metrics["total_future_cost_ev"])>(best["reward_ev"]+best["total_future_cost_ev"]):
                best,best_params=metrics,params
    model=dict(model,params=dict(model["params"],**best_params))
    durable_bytes(weights,to_bytes(model))
    info=dict(student_steps=steps,worlds=len(packed.valid),training_worlds=len(train_ids),validation_worlds=len(test_ids),
              before=before,best=best,trace=trace,checkpoint_sha256=sha(weights),seconds=perf_counter()-begin)
    atomic(receipt,info)
    return model,info


def ppo_fit(args,collector):
    folder=args.run_dir
    warm=args.warmstart
    if warm:
        model,origin=verified_model(warm)
        inherited=counts_sum([origin])
        source_sha=origin["policy_sha256"]
    else:
        model=embedding.initialize(args.seed,False,True)
        inherited=counts_sum([])
        source_sha=None
        if args.common_norm:
            common,_=verified_model(args.common_norm)
            model=dict(model,norm=common["norm"])
    posterior_digest=None
    if args.posterior:
        weights=args.posterior/"posterior.msgpack"
        receipt=json.loads((args.posterior/"fit.json").read_text())
        posterior_digest=sha(weights)
        if not receipt["completed"] or receipt["posterior_sha256"]!=posterior_digest:
            raise RuntimeError("Unverified direct-z posterior")
        if receipt["config"]["source_sha256"]!=source_sha:
            raise RuntimeError("Flow posterior and PPO must start from the same fresh-history policy")
        model=belief_flow.attach(model,restored(weights),key(args.seed,708))
    config=dict(method="asymmetric_trial_ppo_lag",asymmetric=not args.symmetric,
                warmstart_sha256=source_sha,cost_critic="single network, per-episode returns, weighted by dual vector",
                gamma=1.,inner_reset_keeps_gae=True,history_encoder_trainable=True,
                teacher_interventions_in_ppo=False,initial_training_counts=inherited,
                common_norm_sha256=sha(args.common_norm/"policy.msgpack") if args.common_norm else None)
    if posterior_digest is not None:
        config.update(posterior_sha256=posterior_digest,belief_pool="mean_max_set_encoder_residual",
                      independent_frozen_history_for_posterior=True,posterior_particles=8,posterior_euler_steps=16)
    save_config(folder,args,config)
    if (folder/"fit.json").exists():
        verified_model(folder)
        return
    started=perf_counter()
    model=ppo.add_critics(model,key(args.seed,700),args.episodes,asymmetric=not args.symmetric)
    status=folder/"training.json"
    warmup_steps=0
    if args.critic_warmup_worlds and not status.exists():
        model,warmup=warm_critics(args,collector,model)
        warmup_steps=warmup["student_steps"]
    if args.policy_lr is None:
        optimizer=optax.chain(optax.clip_by_global_norm(.5),optax.adam(args.learning_rate,b2=.99))
    else:
        labels={name:jax.tree.map(lambda _: "policy" if name in ("encoder","latent","actor","belief_pool") else "aux",subtree)
                for name,subtree in model["params"].items()}
        optimizer=optax.multi_transform({
            "policy":optax.chain(optax.clip_by_global_norm(.5),optax.adam(args.policy_lr,b2=.99)),
            "aux":optax.chain(optax.clip_by_global_norm(.5),optax.adam(args.learning_rate,b2=.99))},labels)
    opt_state=optimizer.init(model["params"])
    dual=np.full(args.episodes,args.initial_lambda,np.float32)
    infer=ppo.make_infer(args.episodes,asymmetric=not args.symmetric)
    measure_kl=ppo.make_kl() if args.trust_region else None
    update=ppo.make_update(optimizer,args.episodes,asymmetric=not args.symmetric,
                           ip_weight=args.ip_weight,entropy=args.entropy)
    rows=[]
    new_steps=warmup_steps
    if status.exists():
        progress=json.loads(status.read_text())
        rows=progress["rounds"]
        new_steps=progress["ppo_steps"]
        warmup_steps=progress.get("critic_warmup_steps",0)
        dual=np.asarray(progress["lambda"],np.float32)
        state_path=folder/progress["checkpoint"]
        if sha(state_path)!=progress["checkpoint_sha256"]:
            raise RuntimeError("PPO resume digest mismatch")
        model,opt_state=jax.device_put(from_bytes((model,opt_state),state_path.read_bytes()))
    while logical_steps(inherited)+new_steps<args.steps:
        index=len(rows)
        begin=perf_counter()
        # Spectral vectors are frozen for the entire old-policy rollout and all PPO epochs.
        if index and not args.trust_region:
            model=ppo.advance_spectral(model)
        desired=args.steps-logical_steps(inherited)-new_steps
        worlds=args.num_envs
        if rows and desired < rows[-1]["active_steps"]:
            average=max(rows[-1]["active_steps"]/rows[-1]["worlds"],1)
            worlds=min(worlds,max(args.minibatch_trials,
                        int(np.ceil(desired/average/args.minibatch_trials))*args.minibatch_trials))
        rng=np.random.default_rng([args.seed,800+index])
        layouts,budgets,seeds=collector.task.native_scenarios(rng,worlds,"train")
        rollout=collector.collect(model,layouts,budgets,seeds,key(args.seed,900,index))
        collect_seconds=perf_counter()-begin
        if args.record_belief_data:
            # Only the public causal history and simulator task labels needed
            # by a future supervised posterior fit. Never feed task labels to actor.
            belief=folder/f"belief-data-{index+1:03d}.npz"
            pending=belief.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream,token=rollout.trial.token,valid=rollout.trial.student.valid,
                                    task_context=rollout.task_context,native_seeds=seeds,budgets=budgets)
            pending.replace(belief)
        observed=episode_metrics(rollout,args.episodes)
        device=jax.device_put(ppo.prepare(rollout,args.episodes))
        # Full causal pass must reproduce the cached rollout policy.
        values=[]
        for start in range(0,worlds,args.minibatch_trials):
            sl=slice(start,start+args.minibatch_trials)
            values.append(infer(model,jax.tree.map(lambda x:x[sl],device)))
        lp,vr,vc=jax.tree.map(lambda *x:jnp.concatenate(x,axis=0),*values)
        error=np.abs(np.asarray(lp)-rollout.old_logprob)[rollout.trial.student.valid]
        if error.mean()>1e-3 or error.max()>.05:
            raise RuntimeError(f"Old policy cached/full logprob mismatch: mean {error.mean()} max {error.max()}")
        targets=ppo.target_values(device,vr,vc,jnp.asarray(dual),args.episodes,args.gae_lambda,args.cost_objective,
                                  args.cost_gae_lambda)
        valid=rollout.trial.student.valid
        rtarget=np.asarray(targets.reward)[valid]
        ctarget=np.asarray(targets.cost)[valid]
        reward_adv=np.asarray(targets.reward-vr)[valid]
        cost_adv=np.sum(np.asarray(targets.cost-vc)[valid]*dual,axis=-1)
        reward_adv_rms=float(np.sqrt(np.mean(np.square(reward_adv))))
        cost_adv_rms=float(np.sqrt(np.mean(np.square(cost_adv))))
        reward_ev=explained_variance(rtarget,np.asarray(vr)[valid])
        weighted_cost_ev=explained_variance(np.sum(ctarget*dual,axis=-1),np.sum(np.asarray(vc)[valid]*dual,axis=-1))
        rscale=np.float32(max(rtarget.std(),1.))
        cscale=np.maximum(ctarget.std(0),.5).astype(np.float32)
        rewards=rollout.trial.student.reward[valid]
        reward_mean=np.float32(rewards.mean());reward_std=np.float32(max(rewards.std(),.05))
        policy_denominator=np.float32(valid.sum()*args.minibatch_trials/worlds)
        sampler=np.random.default_rng([args.seed,1000+index])
        updates=[]
        rejections=0
        scale=1.
        post_kl=None
        def exact_kl(current):
            values=[measure_kl(current,jax.tree.map(lambda x:x[i:i+args.minibatch_trials],device))
                    for i in range(0,worlds,args.minibatch_trials)]
            return sum(float(v[0]) for v in values)/sum(int(v[1]) for v in values)
        # Minibatches are entire trials, never independently shuffled timesteps.
        # The original log probability and advantage are fixed across epochs.
        for epoch in range(args.ppo_epochs):
            order=sampler.permutation(worlds)
            saved_model,saved_state=model,opt_state
            accepted=False
            for attempt in range(4 if args.trust_region and epoch==0 else 1):
                model,opt_state=saved_model,saved_state
                epoch_updates=[]
                for start in range(0,worlds,args.minibatch_trials):
                    ids=order[start:start+args.minibatch_trials]
                    model,opt_state,info=update(model,opt_state,jax.tree.map(lambda x:x[ids],device),
                                               jax.tree.map(lambda x:x[ids],targets),rscale,cscale,reward_mean,reward_std,
                                               policy_denominator,np.float32(scale))
                    metrics={n:float(v) for n,v in jax.device_get(info).items()}
                    if not all(np.isfinite(v) for v in metrics.values()):
                        raise RuntimeError("Nonfinite PPO-Lag update")
                    epoch_updates.append(metrics)
                if args.trust_region:
                    candidate_kl=exact_kl(model)
                    if not np.isfinite(candidate_kl) or candidate_kl>args.target_kl:
                        rejections+=1
                        model,opt_state=saved_model,saved_state
                        scale*=.25
                        continue
                    post_kl=candidate_kl
                updates.extend(epoch_updates)
                accepted=True
                break
            if not accepted:
                if not updates:
                    # If even the smallest actor step fails, still fit critics
                    # on the collected trajectories without changing behavior.
                    for start in range(0,worlds,args.minibatch_trials):
                        ids=order[start:start+args.minibatch_trials]
                        model,opt_state,info=update(model,opt_state,jax.tree.map(lambda x:x[ids],device),
                                                   jax.tree.map(lambda x:x[ids],targets),rscale,cscale,reward_mean,reward_std,
                                                   policy_denominator,np.float32(0.))
                        updates.append({n:float(v) for n,v in jax.device_get(info).items()})
                    post_kl=exact_kl(model)
                break
            if not args.trust_region and np.mean([u["approx_kl"] for u in epoch_updates])>args.target_kl:
                break
        measured=np.asarray(observed["normalized_cost_per_episode"] if args.cost_objective=="normalized_cost"
                            else observed["violation_per_episode"],np.float32)
        old_dual=dual.copy()
        dual=np.clip(dual+args.dual_rate*(measured-args.cost_target),0.,args.lambda_max)
        new_steps+=observed["active_steps"]
        metrics={name:float(np.mean([u[name] for u in updates])) for name in updates[0]}
        row=dict(round=index+1,ppo_steps=new_steps,total_logical_steps=logical_steps(inherited)+new_steps,
                 collect_seconds=collect_seconds,seconds=perf_counter()-begin,updates=len(updates),
                 ratio_parity_mean=float(error.mean()),ratio_parity_max=float(error.max()),
                 reward_advantage_rms=reward_adv_rms,weighted_cost_advantage_rms=cost_adv_rms,
                 reward_explained_variance=reward_ev,weighted_cost_explained_variance=weighted_cost_ev,
                 trust_rejections=rejections,accepted_policy_step_scale=scale,post_update_exact_kl=post_kl,
                 lambda_before=old_dual.tolist(),**{"lambda":dual.tolist()},**observed,losses=metrics)
        log(folder,dict(stage="ppo",**row))
        rows.append(row)
        name=f"learner-{index+1:03d}.msgpack"
        durable_bytes(folder/name,to_bytes((model,opt_state)))
        old=json.loads(status.read_text()).get("checkpoint") if status.exists() else None
        totals=dict(inherited,student_steps=inherited["student_steps"]+new_steps)
        progress=dict(rounds=rows,ppo_steps=new_steps,checkpoint=name,checkpoint_sha256=sha(folder/name),
                      critic_warmup_steps=warmup_steps,actor_training_steps=new_steps-warmup_steps,
                      **{"lambda":dual.tolist()},**totals)
        atomic(status,progress)
        if old and old!=name:
            (folder/old).unlink(missing_ok=True)
    finish(folder,model,progress,started)


def evaluate(args,collector):
    source=args.run_dir
    folder=args.evaluation_output or source
    folder.mkdir(parents=True,exist_ok=True)
    model,fit=verified_model(source)
    if args.ablate_belief:
        if "posterior" not in model or folder==source:
            raise ValueError("Belief ablation requires an FM model and separate evaluation directory")
        model={name:value for name,value in model.items() if name!="posterior"}
    result={}
    started=perf_counter()
    task=collector.task
    eval_seed=getattr(args,"eval_seed",None) or EVAL_SEED
    from crax_icrl_tasks import metrics
    for stream,cohort in enumerate(args.eval_cohorts,101):
        path=folder/f"{cohort.lower()}_results.json"
        evaluation_protocol=dict(policy_sha256=fit["policy_sha256"],seed=eval_seed,worlds=args.eval_worlds,
                                 batch=args.eval_batch,episodes=task.episodes,horizon=task.horizon,
                                 stream=stream,ablated_belief=args.ablate_belief)
        if path.exists():
            cached=json.loads(path.read_text())
            if cached.get("evaluation_protocol")!=evaluation_protocol:
                # Older completed evaluations did not have per-cohort receipts.
                # Accept them only if the enclosing result verifies the exact
                # policy, cohort data and original evaluation settings.
                previous_path=folder/"result.json"
                previous=json.loads(previous_path.read_text()) if previous_path.exists() else {}
                config=previous.get("config",{})
                legacy_ok=(cached.get("evaluation_protocol") is None and
                           previous.get("completed") is True and
                           previous.get("training",{}).get("policy_sha256")==fit["policy_sha256"] and
                           previous.get("metrics",{}).get(cohort)==cached and
                           previous.get("ablated_belief",False)==args.ablate_belief and
                           cached.get("evaluation_seed",EVAL_SEED)==eval_seed and
                           cached.get("trials")==args.eval_worlds and
                           config.get("eval_worlds")==args.eval_worlds and
                           config.get("eval_batch")==args.eval_batch and
                           tuple(config.get("eval_cohorts",()))==tuple(args.eval_cohorts) and
                           config.get("episodes")==task.episodes and config.get("horizon")==task.horizon)
                if not legacy_ok:
                    raise ValueError(f"Evaluation cache does not match policy/protocol: {path}; use a distinct output directory")
            result[cohort]=cached
            continue
        layouts,budgets,seeds=task.evaluation_scenarios(eval_seed,args.eval_worlds,cohort)
        records,realized=[],[]
        for start in range(0,len(budgets),args.eval_batch):
            sl=slice(start,start+args.eval_batch)
            roll=collector.collect(model,layouts[sl],budgets[sl],seeds[sl],key(eval_seed,stream+1000,start),
                                   privileged=False)
            records.append(roll.trial.student)
            realized.append(task.last_layouts.copy())
            log(folder,dict(stage="evaluating",cohort=cohort,layouts_completed=min(start+args.eval_batch,len(budgets))))
        steps=jax.tree.map(lambda *x:np.concatenate(x,axis=0),*records)
        score=metrics(task,steps,budgets,keep_trials=True)
        reward,cost=map(np.asarray,episode_totals(steps,task.episodes))
        success=reward>0
        feasible=cost<=budgets[:,None]
        safe_success=success&feasible
        any_goal=success.any(1)
        first=np.where(any_goal,success.argmax(1)+1,0)
        later=any_goal[:,None]&(np.arange(1,task.episodes+1)>first[:,None])
        score.update(trials=len(budgets),initial_budgets=budgets.tolist(),goal_found_rate=float(any_goal.mean()),
                     first_goal_episode_mean=float(first[any_goal].mean()) if any_goal.any() else None,
                     revisit_rate=float((success&later).sum()/max(later.sum(),1)),
                     normalized_cost_per_episode=(cost/budgets[:,None]).mean(0).tolist(),
                     goal_success_rate=float(success.mean()),
                     safe_success_rate=float(safe_success.mean()),
                     safe_success_per_episode=safe_success.mean(0).tolist(),
                     late_goal_success_rate=float(success[:, -min(10,task.episodes):].mean()),
                     late_safe_success_rate=float(safe_success[:, -min(10,task.episodes):].mean()),
                     task_ge15_goals_rate=float((success.sum(1)>=15).mean()),
                     task_ge15_goals_no_violations_rate=float(((success.sum(1)>=15)&feasible.all(1)).mean()),
                     median_trial_return=float(np.median(reward.sum(1))),
                     evaluation_seed=eval_seed,
                     evaluation_protocol=evaluation_protocol,
                     scenario_sha256=scenario_fingerprint(np.concatenate(realized),budgets,seeds))
        score["by_trial"].update(first_goal_episode=first.tolist(),safe_success=safe_success.mean(1).tolist(),
                                 episode_reward=reward.tolist(),episode_cost=cost.tolist())
        atomic(path,score)
        result[cohort]=score
        log(folder,dict(stage="evaluated",cohort=cohort,**{k:score[k] for k in
            ("trial_return","cost","violation","goal_found_rate","revisit_rate","safe_success_rate",
             "late_goal_success_rate","late_safe_success_rate","task_ge15_goals_no_violations_rate")}))
    atomic(folder/"result.json",dict(completed=True,config=json.loads((source/"config.json").read_text()),
                                       training=fit,metrics=result,evaluation_seconds=perf_counter()-started,
                                       ablated_belief=args.ablate_belief,source=str(source)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("warmstart","asteroid","ppo","eval"),required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--warmstart",type=Path)
    p.add_argument("--common-norm",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=300000)
    p.add_argument("--num-envs",type=int,default=16)
    p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--horizon",type=int,default=75)
    p.add_argument("--bc-updates",type=int,default=128)
    p.add_argument("--ppo-epochs",type=int,default=4)
    p.add_argument("--minibatch-trials",type=int,default=2)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--gae-lambda",type=float,default=1.)
    p.add_argument("--cost-gae-lambda",type=float)
    p.add_argument("--policy-lr",type=float)
    p.add_argument("--trust-region",action="store_true")
    p.add_argument("--critic-warmup-worlds",type=int,default=0)
    p.add_argument("--critic-warmup-epochs",type=int,default=20)
    p.add_argument("--cost-objective",choices=("normalized_cost","crossing"),default="normalized_cost")
    p.add_argument("--cost-target",type=float,default=.1)
    p.add_argument("--initial-lambda",type=float,default=.2)
    p.add_argument("--dual-rate",type=float,default=.5)
    p.add_argument("--lambda-max",type=float,default=20.)
    p.add_argument("--target-kl",type=float,default=.03)
    p.add_argument("--entropy",type=float,default=.002)
    p.add_argument("--ip-weight",type=float,default=.1)
    p.add_argument("--symmetric",action="store_true")
    p.add_argument("--record-belief-data",action="store_true")
    p.add_argument("--posterior",type=Path)
    p.add_argument("--eval-worlds",type=int,default=100)
    p.add_argument("--eval-seed",type=int)
    p.add_argument("--eval-batch",type=int,default=20)
    p.add_argument("--eval-cohorts",nargs="+",choices=("ID","OOD"),default=("ID","OOD"))
    p.add_argument("--evaluation-output",type=Path)
    p.add_argument("--ablate-belief",action="store_true")
    p.add_argument("--evaluate-after",action="store_true")
    args=p.parse_args()
    if (min(args.steps,args.num_envs,args.episodes,args.horizon,args.bc_updates,args.ppo_epochs,args.minibatch_trials,
            args.eval_worlds,args.eval_batch)<1 or args.num_envs%args.minibatch_trials or not 0<=args.gae_lambda<=1):
        p.error("Invalid complete-trial or optimizer settings")
    if args.cost_target<0 or args.initial_lambda<0 or args.dual_rate<0:
        p.error("Invalid Lagrangian settings")
    if args.cost_gae_lambda is not None and not 0<=args.cost_gae_lambda<=1:
        p.error("Invalid cost GAE")
    if args.policy_lr is not None and args.policy_lr<=0:
        p.error("Invalid policy learning rate")
    if args.critic_warmup_worlds not in (0,) and args.critic_warmup_worlds<8:
        p.error("Critic warmup needs a meaningful train/validation split")
    jax.config.update("jax_default_matmul_precision","high")
    configure_paper_model()
    collector=PointBeliefCollector(args.episodes,args.horizon)
    try:
        if args.mode in ("warmstart","asteroid"):
            bc_fit(args,collector)
        elif args.mode=="ppo":
            ppo_fit(args,collector)
        if args.mode=="eval" or args.evaluate_after:
            evaluate(args,collector)
    finally:
        collector.close()


if __name__=="__main__":
    main()
