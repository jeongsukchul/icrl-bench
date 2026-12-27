"""Inference-only event-consistency ablation with a frozen direct-z FM.

No critic selection and no new policy. Draw identical candidate sets for
each selector. A goal-event probe is trained on the original train task
codes only; observed reward-event position is public at evaluation.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import configure_paper_model
from run_crax_native_direct_z import Collector, load_teacher, read_archive, split_tasks
from run_crax_native_posterior_ppo import evaluate,metrics
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic,log,restored,sha


def fit_probe(archive,tp,settings,output):
    data,receipt=read_archive([archive],tp,settings)
    split=split_tasks(data,8,20265003)
    z=data["z"]; goal=data["context"][:,:2]
    a=np.concatenate((z,np.ones((len(z),1),np.float32)),-1)
    train,test=split["train"],split["test"]
    w=np.linalg.solve(a[train].T@a[train]+.001*np.eye(a.shape[-1]),a[train].T@goal[train])
    pred=a[test]@w
    stat=dict(train_maps=len(train),test_maps=len(test),test_goal_mean_l2=float(np.linalg.norm(pred-goal[test],axis=-1).mean()),
              test_goal_rmse=float(np.sqrt(np.mean((pred-goal[test])**2))),
              split_seed=20265003,train_seeds=data["seed"][train].tolist(),
              archive_sha256=[r["sha256"] for r in receipt],weights=w.tolist())
    atomic(output,stat)
    return stat


def make_actor(nfe,particles,selector,w,settings):
    @partial(jax.jit,donate_argnums=(4,))
    def act(model,params,x,previous_z,cache,t,sk,ak,refresh):
        h,cache=net.cached_sequence(model["params"]["encoder"],model["spectral"],
                          model["stats"]["norm"],x[...,:adapter.FRAME_SIZE],cache,t)
        h=adapter.condition(h,x)
        n0=jax.random.normal(sk,(len(x),1,settings.code_size))
        n1=jax.random.normal(jax.random.fold_in(sk,37),(len(x),particles-1,settings.code_size))
        noise=jnp.concatenate((n0,n1),1)
        z,clip=adapter.decode(adapter.samples(model["params"],"fm",h,noise,nfe),model["stats"])
        seen=x[:,32]>0.
        if selector=="goal_compat":
            # Consistency of a candidate's decoded reward location with the
            # completed *public* goal event(s). This is deterministic
            # proposal ranking, NOT a second Bayesian likelihood update.
            goal=z@w[:-1]+w[-1]
            d=jnp.square(goal-x[:,None,34:36]).sum(-1)
            index=jnp.where(seen,jnp.argmin(d,axis=1),0)
        elif selector=="latent_medoid":
            # A sampled representative, not an unbounded averaged code.
            d=jnp.square(z-z.mean(1,keepdims=True)).sum(-1)
            index=jnp.where(seen,jnp.argmin(d,axis=1),0)
        elif selector=="random":
            index=jnp.zeros(len(x),jnp.int32)
        else:
            raise ValueError(selector)
        chosen=z[jnp.arange(len(x)),index]
        z=jnp.where(refresh[:,None],chosen,previous_z)
        mean,ls=teacher.action_from_code(params,x[:,:teacher.PUBLIC_SIZE],z,settings)
        raw=mean+jnp.exp(ls)*jax.random.normal(ak,mean.shape)
        return jnp.tanh(raw),z,clip[jnp.arange(len(x)),index],cache
    return act


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--probe",type=Path,required=True)
    p.add_argument("--selector",choices=("random","goal_compat","latent_medoid"),required=True)
    p.add_argument("--particles",type=int,default=16)
    p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--seed",type=int,default=20265010)
    p.add_argument("--worlds",type=int,default=32)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--cohorts",nargs="+",choices=("ID","OOD"),default=["ID"])
    args=p.parse_args()
    jax.config.update("jax_default_matmul_precision","highest")
    configure_paper_model()
    tp,settings,digest=load_teacher(args.teacher)
    fit=json.loads((args.model_dir/"fit.json").read_text())
    if fit["method"]!="fm" or not fit.get("evidence_memory") or fit["teacher_sha256"]!=digest or sha(args.model_dir/"adapter.msgpack")!=fit["adapter_sha256"]:
        raise RuntimeError("Need verified evidence FM")
    model=restored(args.model_dir/"adapter.msgpack")
    probe=fit_probe(args.archive,tp,settings,args.probe) if not args.probe.exists() else json.loads(args.probe.read_text())
    w=jnp.asarray(probe["weights"],jnp.float32)
    args.run_dir.mkdir(parents=True,exist_ok=True)
    collector=Collector("fm",args.nfe,settings,"step",True,True)
    collector.act=make_actor(args.nfe,args.particles,args.selector,w,settings)
    config=dict(method=args.selector,teacher_sha256=digest,adapter_sha256=fit["adapter_sha256"],
         probe_sha256=sha(args.probe),particles=args.particles,nfe=args.nfe,seed=args.seed,worlds=args.worlds,
         batch=args.batch,stochastic=True,selector_after_observed_goal_only=True,student_q=False)
    atomic(args.run_dir/"config.json",config)
    try:
        for cohort in args.cohorts:
            out=evaluate(collector,model,tp,args.seed,cohort,args.worlds,args.batch)
            out.update(evaluation_protocol=dict(**config,cohort=cohort))
            atomic(args.run_dir/f"{cohort.lower()}_results.json",out)
            log(args.run_dir,dict(stage="evaluation_complete",cohort=cohort,**metrics(out),seconds=out["seconds"]))
    finally:
        collector.close()


if __name__=="__main__":main()
