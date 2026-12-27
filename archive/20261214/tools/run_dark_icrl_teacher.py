"""GPU-batched constrained PPO Teacher for single-episode Dark ICRL tasks."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes, from_bytes
import jax
import jax.numpy as jnp
import numpy as np

from dark_icrl_protocol import TASK_NAMES, Protocol, create_task, key
from crax_scared_tasks import scenario_fingerprint
from run_crax_native_latent_teacher import flatten, permutations
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha


VALIDATION_SEED=20266403
EVALUATION_SEED=20266503


def evaluate(protocol,params,settings,seed,stream,worlds,cohort):
    designs=protocol.scenarios(seed,stream,worlds,cohort)
    _,events,final=protocol.teacher_collector(settings)(params,*designs,key(seed,stream+100))
    result=protocol.score(events,designs[1],final,keep_trials=True)
    result["scenario_sha256"]=scenario_fingerprint(*designs)
    result["seed"]=seed
    result["worlds"]=worlds
    return result


def rank(result,velocity):
    success=result["trial_return"] if velocity else result["safe_success_rate"]
    violation=result["violation"]
    # Prefer the predeclared viable cost range once it is reached, then
    # optimize task performance. Report all metrics irrespective of rank.
    return (violation<=.10 if velocity else False,success,-violation)


def train(args):
    folder=args.run_dir
    limits = None if args.car_command_speed_max is None else dict(
        speed_max=args.car_command_speed_max, steer_max=args.car_command_steer_max)
    task=create_task(args.task,args.horizon,wheel_speed=args.wheel_speed,command_limits=limits)
    protocol=Protocol(task,shaping=args.shaping,reward_shaping=args.reward_shaping,
                      failure_penalty=args.failure_penalty)
    settings=protocol.settings(args.seed,args.latent_dim,args.width,args.learning_rate,
                                context_mode=args.context_mode,gamma=args.gamma)
    config=dict(task=args.task,horizon=args.horizon,episodes=1,seed=args.seed,worlds=args.worlds,
                ppo_epochs=args.ppo_epochs,minibatch=args.minibatch,settings=asdict(settings),
                shaping=protocol.shaping,reward_shaping=args.reward_shaping,failure_penalty=args.failure_penalty,
                cost_target=args.cost_target,dual_rate=args.dual_rate,
                initial_lambda=args.initial_lambda,target_kl=args.target_kl,
                budget_scale=protocol.budget_scale,validation_seed=VALIDATION_SEED,
                validation_worlds=args.val_worlds,validation_interval=args.val_interval,
                observation_scale=np.asarray(protocol.obs_scale).tolist(),
                static_context="task-defined normalized private context",
                cost_normalization="sum cost / max(initial budget,1)")
    if args.task=="darkracecar":
        config["wheel_speed"]=args.wheel_speed
    if limits is not None:
        config["command_limits"]=limits
    policy_source = None
    if args.from_policy is not None:
        source_cfg=json.loads((args.from_policy/"config.json").read_text())
        source_fit=json.loads((args.from_policy/"fit.json").read_text())
        policy_source=args.from_policy/"policy.msgpack"
        fields=("task","settings","wheel_speed","command_limits")
        if any(source_cfg.get(k)!=config.get(k) for k in fields):
            raise ValueError("Policy initialization requires the same task, sensors, command range, and network")
        if not source_fit["completed"] or sha(policy_source)!=source_fit["policy_sha256"]:
            raise ValueError("Policy initialization requires a verified checkpoint")
        config["policy_origin"]=dict(path=str(args.from_policy), steps=source_fit["steps"],
                                     horizon=source_cfg["horizon"], sha256=source_fit["policy_sha256"])
    folder.mkdir(parents=True,exist_ok=True)
    def previous_config(path):
        previous=json.loads(path.read_text())
        if previous.get("task")=="darkracecar":
            previous.setdefault("wheel_speed","mean")
        return previous
    if (folder/"config.json").exists() and previous_config(folder/"config.json")!=config:
        raise RuntimeError("Use a new folder for a different Teacher configuration")
    atomic(folder/"config.json",config)
    if args.from_run is not None and not (folder/"progress.json").exists():
        source=args.from_run
        previous=json.loads((source/"progress.json").read_text())
        source_config=previous_config(source/"config.json")
        source_fit=json.loads((source/"fit.json").read_text())
        if source_config!=config or source_fit["steps"]!=previous["steps"]:
            raise RuntimeError("Continuation requires the exact completed learner configuration")
        checkpoint=source/previous["checkpoint"]
        if sha(checkpoint)!=previous["checkpoint_sha256"] or sha(source/"policy.msgpack")!=source_fit["policy_sha256"]:
            raise RuntimeError("Corrupt continuation source")
        durable_bytes(folder/previous["checkpoint"],checkpoint.read_bytes())
        durable_bytes(folder/"policy.msgpack",(source/"policy.msgpack").read_bytes())
        atomic(folder/"continuation_origin.json",dict(source=str(source),steps=previous["steps"],
                    policy_sha256=source_fit["policy_sha256"],checkpoint_sha256=previous["checkpoint_sha256"]))
        atomic(folder/"progress.json",previous)
    start=perf_counter()
    p=model.initialize(key(args.seed,11),settings)
    if policy_source is not None and not (folder/"progress.json").exists():
        p=from_bytes(p,policy_source.read_bytes())
    opt=model.make_optimizer(settings)
    state=opt.init(p)
    collect=protocol.teacher_collector(settings)
    validate_collect=protocol.teacher_collector(settings)
    targets=model.make_targets(settings)
    epoch=model.make_epoch(settings,opt)
    audit=model.make_policy_audit(settings)
    progress=dict(round=0,steps=0,multiplier=args.initial_lambda,best=None,
                  best_step=0,validation=[],seconds=0.)
    if (folder/"progress.json").exists():
        progress=json.loads((folder/"progress.json").read_text())
        ck=folder/progress["checkpoint"]
        if sha(ck)!=progress["checkpoint_sha256"]:
            raise RuntimeError("Corrupt Teacher checkpoint")
        p,state=from_bytes((p,state),ck.read_bytes())
    inherited_seconds=progress["seconds"]
    val=protocol.scenarios(VALIDATION_SEED,13,args.val_worlds,"ID")
    best=tuple(progress["best"]) if progress["best"] is not None else None

    def validate():
        nonlocal best
        _,events,final=validate_collect(p,*val,key(VALIDATION_SEED,131))
        measured=protocol.score(events,val[1],final)
        # Use the same initial policy action RNG on all selection rounds.
        candidate=rank(measured,protocol.velocity)
        if best is None or candidate>best:
            best=candidate
            progress.update(best=list(best),best_step=progress["steps"])
            durable_bytes(folder/"policy.msgpack",to_bytes(p))
        row=dict(steps=progress["steps"],**measured)
        progress["validation"].append(row)
        log(folder,dict(stage="validation",best_step=progress["best_step"],**row))

    while progress["steps"]<args.steps:
        r=progress["round"]
        begin=perf_counter()
        layouts,budgets,seeds=protocol.scenarios(args.seed,20,args.worlds,"train",r)
        batch,events,final=collect(p,layouts,budgets,seeds,key(args.seed,21,r))
        rollout_seconds=perf_counter()-begin
        valid=np.asarray(batch.valid)
        active=int(valid.sum())
        if active==0:
            raise RuntimeError("Teacher collection produced no valid transitions")
        measured=protocol.score(events,budgets,final)
        observation_cost=float(np.mean(np.asarray(events.cost).sum(0)/np.maximum(budgets,1.)))
        progress["multiplier"]=float(np.clip(progress["multiplier"]+args.dual_rate*
                                             (observation_cost-args.cost_target),0,100.))
        target=targets(batch)
        flat_batch=jax.tree.map(flatten,batch)
        flat_target=jax.tree.map(flatten,target)
        start_learner=perf_counter()
        losses=[]
        max_kl=0.
        for indices,masks in permutations(valid,args.minibatch,args.ppo_epochs,
                                          np.random.default_rng([args.seed,22,r])):
            p,state,loss=epoch(p,state,flat_batch,flat_target,indices,masks,np.float32(progress["multiplier"]))
            values=np.asarray(loss)
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite constrained PPO update")
            losses.append(values.tolist())
            kl,error=map(float,audit(p,batch))
            max_kl=max(max_kl,kl)
            if not np.isfinite(kl+error):
                raise RuntimeError("Nonfinite PPO policy audit")
            if kl>args.target_kl:
                break
        previous=progress["steps"]
        progress["steps"]+=active
        progress["round"]+=1
        progress["seconds"]=inherited_seconds+perf_counter()-start
        log(folder,dict(stage="training",round=progress["round"],steps=progress["steps"],
                        multiplier=progress["multiplier"],normalized_cost=observation_cost,
                        exact_kl=max_kl,epochs=len(losses),rollout_seconds=rollout_seconds,
                        learn_seconds=perf_counter()-start_learner,loss=losses[-1],
                        **measured))
        if (best is None or progress["steps"]>=args.steps or
            previous//args.val_interval<progress["steps"]//args.val_interval):
            validate()
        checkpoint=folder/f"learner-{progress['round']:05d}.msgpack"
        durable_bytes(checkpoint,to_bytes((p,state)))
        prev=progress.get("checkpoint")
        progress.update(checkpoint=checkpoint.name,checkpoint_sha256=sha(checkpoint))
        atomic(folder/"progress.json",progress)
        if prev is not None and prev!=checkpoint.name:
            (folder/prev).unlink(missing_ok=True)
    p=restored(folder/"policy.msgpack")
    scores={cohort:evaluate(protocol,p,settings,EVALUATION_SEED,101+i,args.eval_worlds,cohort)
            for i,cohort in enumerate(("ID","OOD"))}
    origin=config.get("policy_origin",{}).get("steps",0)
    fit=dict(completed=True,policy_sha256=sha(folder/"policy.msgpack"),settings=asdict(settings),
             steps=origin+progress["steps"],selected_steps=origin+progress["best_step"],
             seconds=progress["seconds"])
    if policy_source is not None:
        fit.update(inherited_steps=origin, stage_steps=progress["steps"])
    atomic(folder/"fit.json",fit)
    atomic(folder/"result.json",dict(completed=True,config=config,training=progress,
                                      metrics=scores,policy_sha256=sha(folder/"policy.msgpack")))
    for cohort,value in scores.items():
        log(folder,dict(stage="evaluation",cohort=cohort,
                        **{k:v for k,v in value.items() if k!="by_trial"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASK_NAMES,required=True)
    initialization=p.add_mutually_exclusive_group()
    initialization.add_argument("--from-run",type=Path)
    initialization.add_argument("--from-policy",type=Path,
                                help="Initialize a new training stage from a verified policy, with fresh optimizer state.")
    p.add_argument("--wheel-speed",choices=("rear","mean"),default="rear")
    p.add_argument("--car-command-speed-max",type=float)
    p.add_argument("--car-command-steer-max",type=float)
    p.add_argument("--require-gpu",action="store_true")
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1000000)
    p.add_argument("--horizon",type=int,default=300)
    p.add_argument("--worlds",type=int,default=256)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--context-mode",choices=("latent","blind","raw"),default="latent")
    p.add_argument("--latent-dim",type=int,default=16)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--gamma",type=float,default=.995)
    p.add_argument("--shaping",type=float,default=1.)
    p.add_argument("--reward-shaping",choices=("potential","progress"),default="potential")
    p.add_argument("--failure-penalty",type=float,default=0.)
    p.add_argument("--ppo-epochs",type=int,default=6)
    p.add_argument("--minibatch",type=int,default=512)
    p.add_argument("--initial-lambda",type=float,default=.2)
    p.add_argument("--cost-target",type=float,default=.25)
    p.add_argument("--dual-rate",type=float,default=.15)
    p.add_argument("--target-kl",type=float,default=.02)
    p.add_argument("--val-worlds",type=int,default=64)
    p.add_argument("--val-interval",type=int,default=150000)
    p.add_argument("--eval-worlds",type=int,default=128)
    args=p.parse_args()
    if min(args.steps,args.horizon,args.worlds,args.ppo_epochs,args.minibatch,
           args.val_worlds,args.val_interval,args.eval_worlds)<1:
        p.error("Positive training counts required")
    caps=(args.car_command_speed_max,args.car_command_steer_max)
    if any(x is not None for x in caps) and (args.task!="darkracecar" or any(x is None for x in caps)):
        p.error("Specify both command limits for DarkRacecar only")
    jax.config.update("jax_default_matmul_precision","highest")
    if args.require_gpu and (jax.default_backend()!="gpu" or len(jax.local_devices())!=1):
        p.error("Exactly one JAX GPU must be visible")
    train(args)


if __name__=="__main__":
    main()
