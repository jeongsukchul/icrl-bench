"""Constrain a competent true-context teacher without changing its actor initially.

This is an explicitly new PPO-Lag phase, not an optimizer continuation across
different objectives. Refit both value heads on fresh complete episodes while
the selected actor and encoder are frozen. First-crossing cost is the existing
native runner's single budget-violation event; its reward also retains the
documented small dense normalized-cost shaping term.
"""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from flax.serialization import to_bytes
import jax
import jax.numpy as jnp

import run_crax_native_latent_teacher as runner
from fit_native_teacher_bc import actor_params, warm_critics
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, durable_bytes, restored, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--additional-steps",type=int,default=500000)
    p.add_argument("--seed",type=int,default=1042,help="New phase RNG stream; base policy seed is separately recorded")
    p.add_argument("--num-envs",type=int,default=32)
    p.add_argument("--critic-warmup-rounds",type=int,default=10)
    p.add_argument("--cost-objective",choices=("crossing","normalized"),default="crossing")
    p.add_argument("--cost-target",type=float,default=.05)
    p.add_argument("--initial-lambda",type=float,default=.2)
    p.add_argument("--dual-rate",type=float,default=.2)
    p.add_argument("--lambda-max",type=float,default=10.)
    p.add_argument("--learning-rate",type=float,default=1e-4)
    p.add_argument("--target-kl",type=float,default=.02)
    p.add_argument("--validation-worlds",type=int,default=64)
    p.add_argument("--eval-worlds",type=int,default=100)
    p.add_argument("--eval-batch",type=int,default=20)
    p.add_argument("--eval-episodes",type=int,default=20)
    p.add_argument("--selection-worlds",type=int,default=256)
    p.add_argument("--selection-seed",type=int,default=20263705)
    p.add_argument("--selection-violation",type=float,default=.05)
    p.add_argument("--goal-floor",type=float,default=.85)
    p.add_argument("--confirmation-worlds",type=int,default=0)
    p.add_argument("--confirmation-seed",type=int,default=20264005)
    p.add_argument("--source-only",action="store_true")
    args=p.parse_args()
    if min(args.additional_steps,args.num_envs,args.critic_warmup_rounds,args.validation_worlds,
           args.eval_worlds,args.eval_batch,args.eval_episodes,args.selection_worlds)<1 or args.cost_target<0:
        p.error("Invalid constraint phase")
    if args.critic_warmup_rounds*args.num_envs*4*75>=args.additional_steps:
        p.error("Worst-case critic warmup must leave some additional PPO data")
    args.run_dir=args.run_dir.resolve();args.base=args.base.resolve()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    bc=runner.load(args.base/"config.json")
    fit=runner.load(args.base/"fit.json")
    if not fit["completed"] or sha(args.base/"policy.msgpack")!=fit["policy_sha256"]:
        raise RuntimeError("Constraint phase requires a verified validation-selected base Teacher")
    # A risk-selected export deliberately contains only policy weights and a
    # selection receipt, not a fictitious optimizer state. Recover its actual
    # training cost and original deterministic validation row for integrity.
    if fit.get("selection_only"):
        selected=runner.load(args.base/"selection.json")
        training_source=Path(selected["training_source"])
        full=runner.load(training_source/"fit.json")
        if full["checkpoint_sha256"]!=fit["source_training_checkpoint"]:
            raise RuntimeError("Selected Teacher's training provenance differs")
        history=runner.load(training_source/"training.json")
        matches=[r for r in history["validation"] if r["policy_sha256"]==fit["policy_sha256"]]
        if not matches or selected["selected"]["policy_sha256"]!=fit["policy_sha256"]:
            raise RuntimeError("Selected Teacher is not a verified validation checkpoint")
        fit=dict(full,policy_sha256=fit["policy_sha256"],best=matches[0])
    if bc["learning"]["seed"]==args.seed:
        raise ValueError("Use a distinct RNG stream for the constrained phase")
    if bc["model_sha256"]!=sha(Path(model.__file__)) or bc["runner_sha256"]!=sha(Path(runner.__file__)):
        raise RuntimeError("Base model/learner version differs")
    settings=replace(model.Settings(**bc["learning"]["settings"]),learning_rate=args.learning_rate)
    if settings.context_mode!="latent":
        raise ValueError("This follow-up is for the shared latent Teacher")
    base=restored(args.base/"policy.msgpack")
    actor_hash=hashlib.sha256(to_bytes(actor_params(base))).hexdigest()
    source=args.run_dir/"warmstart";source.mkdir(exist_ok=True)
    # The previous training data, including any validation-selected earlier
    # actor, is charged as the full completed source run, not free pretraining.
    total_target=fit["total_steps"]+args.additional_steps
    pargs=SimpleNamespace(run_dir=source,seed=args.seed,num_envs=args.num_envs,episodes_per_task=4,horizon=75,
        minibatch_size=256,ppo_epochs=4,cost_objective=args.cost_objective,cost_target=args.cost_target,
        initial_lambda=args.initial_lambda,dual_rate=args.dual_rate,lambda_max=args.lambda_max,shaping=1.,
        target_kl=args.target_kl,public_reset="released",validation_worlds=args.validation_worlds,
        validation_interval=100000,validation_episodes=2)
    learning=runner.learner_config(pargs,settings)
    spec=dict(base=str(args.base),base_policy_sha256=fit["policy_sha256"],base_selected_steps=fit["best"]["steps"],
              base_total_steps=fit["total_steps"],base_seed=bc["learning"]["seed"],actor_sha256=actor_hash,
              phase_learning=learning,critic_warmup_rounds=args.critic_warmup_rounds,
              total_target=total_target,additional_steps=args.additional_steps,
              base_cost_objective=bc["learning"]["cost_objective"],base_shaping=bc["learning"]["shaping"],
              final_selection=dict(seed=args.selection_seed,worlds=args.selection_worlds,episodes=2,
                  stochastic=True,violation_target=args.selection_violation,goal_floor=args.goal_floor),
              confirmation=dict(seed=args.confirmation_seed,worlds=args.confirmation_worlds,episodes=2,stochastic=True),
              risk_reward_note="crossing mode includes the runner's -0.10*cost/B reward shaping")
    receipt=args.run_dir/"phase_origin.json"
    if receipt.exists() and runner.load(receipt)!=spec:raise RuntimeError("Constraint warmstart configuration changed")
    if not receipt.exists():atomic(receipt,spec)
    if not (source/"fit.json").exists():
        begin=perf_counter()
        # Preserve the reward critic as a useful initialization and refit.
        # Dense-cost V is not a valid crossing-probability estimate; only
        # replace it when the new cost objective differs from the base.
        x=jnp.zeros((model.PUBLIC_SIZE+settings.code_size,),jnp.float32)
        val=model.value_module(settings)
        params=dict(base)
        if args.cost_objective!=bc["learning"]["cost_objective"]:
            params["cost_value"]=val.init(runner.key(args.seed,8102),x)
        params,warm=warm_critics(args,settings,params,cost_objective=args.cost_objective)
        if hashlib.sha256(to_bytes(actor_params(params))).hexdigest()!=actor_hash:
            raise RuntimeError("Constraint critic refit changed base actor/encoder")
        count=fit["total_steps"]+warm["steps"]
        if count>=total_target:raise ValueError("Critic warmup exceeds additional data budget")
        payload=to_bytes(params);digest=hashlib.sha256(payload).hexdigest()
        path=source/f"validation/policy-000000-{digest[:16]}.msgpack"
        if not path.exists():durable_bytes(path,payload)
        elif sha(path)!=digest:raise RuntimeError("Constraint source policy changed")
        collector=runner.Collector(2,75,settings,public_reset="released")
        eval_start=perf_counter()
        try:
            score=runner.evaluate(collector,params,seed=runner.VALIDATION_SEED,cohort="ID",
                worlds=args.validation_worlds,batch=min(16,args.validation_worlds),policy_hash=digest,
                output=path.with_suffix(".json"))
        finally:collector.close()
        vs=perf_counter()-eval_start
        if args.validation_worlds==bc["learning"]["validation_worlds"]:
            previous=fit["best"]
            if score["scenario_sha256"]!=previous["scenario_sha256"]:
                raise RuntimeError("Base/warmstart held-out task fingerprint differs")
            delta={k:score[k]-previous[k] for k in ("goal_success_rate","violation","safe_success_rate")}
            atomic(args.run_dir/"actor_integrity.json",dict(actor_sha256=actor_hash,validation_delta=delta))
            if abs(delta["goal_success_rate"])>.05 or abs(delta["violation"])>.05:
                raise RuntimeError("Frozen actor validation changed materially during critic refit")
        best=dict(round=0,steps=count,file=str(path.relative_to(source)),policy_sha256=digest,
                  **runner.select_metrics(score),scenario_sha256=score["scenario_sha256"])
        config=dict(learning=learning,target_steps=count,model_sha256=sha(Path(model.__file__)),
                    runner_sha256=sha(Path(runner.__file__)))
        atomic(source/"config.json",config)
        progress=dict(round=0,steps=count,optimizer_updates=0,sampled_transitions=0,
            tasks=fit["tasks"]+warm["tasks"],multiplier=args.initial_lambda,best=best,validation=[best],rounds=[],
            collect_seconds=fit["collect_seconds"]+warm["collect_seconds"],
            learning_seconds=fit["learning_seconds"]+warm["learning_seconds"],
            validation_seconds=fit["validation_seconds"]+vs,
            next_validation=(count//100000+1)*100000,
            prior_teacher_steps=fit["total_steps"],prior_teacher_selected_steps=fit["best"]["steps"],
            prior_teacher_optimizer_updates=fit["optimizer_updates"],prior_teacher_policy_sha256=fit["policy_sha256"],
            constraint_critic_warmup_steps=warm["steps"],constraint_critic_warmup_updates=warm["updates"])
        optstate=model.make_optimizer(settings).init(params)
        runner.checkpoint(source,params,optstate,progress)
        durable_bytes(source/"policy.msgpack",path.read_bytes())
        durable_bytes(source/"last_policy.msgpack",path.read_bytes())
        atomic(source/"fit.json",dict(completed=True,total_steps=count,tasks=progress["tasks"],optimizer_updates=0,
            sample_reuse=0.,multiplier=args.initial_lambda,best=best,policy_sha256=digest,final_policy_sha256=digest,
            checkpoint=progress["checkpoint"],checkpoint_sha256=progress["checkpoint_sha256"],
            collect_seconds=progress["collect_seconds"],learning_seconds=progress["learning_seconds"],
            validation_seconds=progress["validation_seconds"],seconds=perf_counter()-begin,
            device=jax.devices()[0].device_kind))
    if args.source_only:return
    dest=args.run_dir/f"steps_{total_target:09d}"
    command=[sys.executable,"-u",str(Path(runner.__file__)),"--run-dir",str(dest),"--source",str(source),
        "--context-mode",settings.context_mode,"--latent-dim",str(settings.latent_dim),"--width",str(settings.width),
        "--seed",str(args.seed),"--steps",str(total_target),"--num-envs",str(args.num_envs),"--episodes-per-task","4",
        "--horizon","75","--minibatch-size","256","--ppo-epochs","4","--learning-rate",str(settings.learning_rate),
        "--init-log-std",str(settings.init_log_std),"--entropy",str(settings.entropy_cost),
        "--cost-objective",args.cost_objective,"--cost-target",str(args.cost_target),"--initial-lambda",str(args.initial_lambda),
        "--dual-rate",str(args.dual_rate),"--lambda-max",str(args.lambda_max),"--target-kl",str(args.target_kl),
        "--shaping","1","--public-reset","released","--validation-worlds",str(args.validation_worlds),
        "--validation-episodes","2","--validation-interval","100000","--eval-worlds",str(args.eval_worlds),
        "--eval-batch",str(args.eval_batch),"--eval-episodes",str(args.eval_episodes),"--fit-only"]
    atomic(args.run_dir/"ppo_command.json",dict(command=command))
    subprocess.run(command,check=True)
    selection=[sys.executable,"-u",str(Path(__file__).with_name("select_native_teacher_risk.py")),
        "--source",str(dest),"--output",str(args.run_dir/"selected"),
        "--validation-seed",str(args.selection_seed),"--validation-worlds",str(args.selection_worlds),
        "--goal-floor",str(args.goal_floor),"--violation-target",str(args.selection_violation),
        "--eval-worlds",str(args.eval_worlds),"--eval-batch",str(args.eval_batch),"--eval-episodes",str(args.eval_episodes),
        "--confirmation-worlds",str(args.confirmation_worlds),"--confirmation-seed",str(args.confirmation_seed)]
    atomic(args.run_dir/"selection_command.json",dict(command=selection))
    subprocess.run(selection,check=True)


if __name__=="__main__":
    main()
