"""ID-only learned cost likelihood, independently of a deterministic interval filter.

Fit a positive-speed-slope Bernoulli classifier p(c|speed,z) to observed
transitions, or to counterfactual ID cost relabels. No target m appears as
the supervised output of the classifier. Evaluate Bayes posterior inference
on counterfactual held-out threshold histories with the same observed
velocities. This is an estimator stress test, not a closed-loop OOD rollout.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
import jax
import jax.numpy as jnp

from fit_crax_cost_metric_flow import read_trials
import run_crax_multitask_posterior as run
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.envs.crax.velocity_trial import PAPER_TRAIN_LIMITS
from icrl_bench.artifacts import atomic, restored, sha


def fit(s,m,c,ztable,limits,mean,std,*,l2=1e-7):
    ids=np.argmin(np.abs(m[:,None]-limits[None,:]),axis=1)
    z=(ztable[ids]-mean)/std
    x=np.concatenate((s[:,None],z,np.ones((len(s),1))),-1).astype(np.float64)
    y=c.astype(np.float64)
    reg=np.ones(x.shape[1])*l2
    reg[-1]=0.
    # Coefficients have a positive speed slope. The conditional threshold
    # is - (w_z * z + bias)/w_speed, and temperature 1/w_speed.
    init=np.zeros(x.shape[1])
    init[0],init[-1]=20.,-15.
    def objective(w):
        logits=x@w
        loss=np.mean(np.logaddexp(0.,logits)-y*logits)+.5*np.sum(reg*w*w)
        grad=x.T@(expit(logits)-y)/len(y)+reg*w
        return loss,grad
    result=minimize(objective,init,jac=True,method="L-BFGS-B",
                    bounds=[(.1,500.)]+[(None,None)]*(len(init)-1),
                    options=dict(maxiter=400,ftol=1e-11,gtol=1e-7))
    if not np.isfinite(result.x).all():
        raise RuntimeError("Nonfinite cost classifier")
    w=result.x
    return dict(w=(-w[1:-1]/(w[0]*std)).tolist(),
                b=float((-w[-1]+np.dot(w[1:-1],mean/std))/w[0]),
                temperature=float(1./w[0]),loss=float(result.fun),iterations=int(result.nit),
                converged=bool(result.success),message=str(result.message),
                positive_fraction=float(y.mean()))


def predict(model,z,s):
    return (s-(z@np.asarray(model["w"])+model["b"]))/model["temperature"]


def validation(model,s,m,c,ztable,limits):
    ids=np.argmin(np.abs(m[:,None]-limits[None,:]),axis=1)
    threshold=ztable@np.asarray(model["w"])+model["b"]
    logit=(s-threshold[ids])/model["temperature"]
    p=expit(logit)
    return dict(bce=float(np.mean(np.logaddexp(0.,logit)-c*logit)),brier=float(np.mean((p-c)**2)),
                classification_accuracy=float(((p>=.5)==c).mean()),
                train_grid_threshold_mae=float(np.mean(np.abs(threshold-limits))),
                thresholds=threshold.tolist())


def audit(s,actual,grid,threshold,temperature):
    # At prefix t only cost/speed from completed transitions 0..t-1 appear.
    # Grid and logits are fixed without access to the evaluation m.
    positions=np.arange(0,2000,20)
    out=[]
    c=(s>actual[:,None]).astype(np.float32)
    for first in range(0,len(s),4):
        ss=s[first:first+4];cc=c[first:first+4]
        # float32 is sufficient at the fixed grid/temperature; normalize
        # in log space after the cumulative likelihood.
        d=(ss[...,None]-threshold[None,None,:])/temperature
        ll=-np.logaddexp(0.,-(2.*cc[...,None]-1.)*d)
        cumulative=np.cumsum(ll,axis=1,dtype=np.float32)
        lp=np.concatenate((np.zeros((len(ss),1,len(grid)),np.float32),
                           cumulative[:,positions[1:]-1]),axis=1)
        p=np.exp(lp-logsumexp(lp,axis=-1,keepdims=True))
        mean=p@grid
        cdf=np.cumsum(p,axis=-1)
        low=grid[np.minimum((cdf<.05).sum(-1),len(grid)-1)]
        high=grid[np.minimum((cdf<.95).sum(-1),len(grid)-1)]
        y=actual[first:first+4,None]
        error=np.abs(mean-y)
        out.append(dict(mae=error,bias=mean-y,coverage90=(y>=low)&(y<=high),width=high-low))
    metrics={k:np.concatenate([r[k] for r in out],0) for k in out[0]}
    return {name:{k:float(x[:,mask].mean()) for k,x in metrics.items()} for name,mask in (
        ("episode1",positions<200),("after_episode1",positions>=200),("all",np.ones(len(positions),bool)))}


def exact_audit(s,actual):
    p=np.arange(0,2000,20)
    c=s>actual[:,None]
    lo=np.concatenate((np.zeros((len(s),1)),np.maximum(0.,np.maximum.accumulate(np.where(~c,s,0.),1))),1)[:,p]
    hi=np.concatenate((np.ones((len(s),1)),np.minimum(1.,np.minimum.accumulate(np.where(c,s,1.),1))),1)[:,p]
    mean=(lo+hi)/2
    ql=lo+.05*(hi-lo);qh=lo+.95*(hi-lo)
    d=dict(mae=np.abs(mean-actual[:,None]),bias=mean-actual[:,None],
           coverage90=(actual[:,None]>=ql)&(actual[:,None]<=qh),width=qh-ql)
    return {name:{k:float(x[:,mask].mean()) for k,x in d.items()} for name,mask in (
        ("episode1",p<200),("after_episode1",p>=200),("all",np.ones(len(p),bool)))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--train-archives",nargs="+",type=Path,required=True)
    p.add_argument("--val-archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sample-count",type=int,default=131072)
    p.add_argument("--seed",type=int,default=46)
    args=p.parse_args()
    if jax.default_backend()!="cpu":
        raise RuntimeError("Use CPU for this small deterministic classifier study")
    args.out.mkdir(parents=True,exist_ok=False)
    f=run.read(args.source/"teacher_fit.json")
    path=args.source/"teacher.msgpack"
    if sha(path)!=f["sha256"]:
        raise RuntimeError("Teacher receipt mismatch")
    params=restored(path);settings=teacher.TaskSettings(**f["settings"])
    limits=np.asarray(PAPER_TRAIN_LIMITS,np.float32)
    ztable=np.asarray(teacher.encode_context(params,jnp.asarray(limits[:,None]-1.),settings))
    mean=ztable.mean(0);std=np.maximum(ztable.std(0),.05)
    speeds=[];costs=[];actual=[];receipts=[]
    for i,archive in enumerate(args.train_archives):
        d,r=read_trials(archive,256,[args.seed,41,i])
        speeds.append(d["frames"][:,1:,-7].reshape(-1))
        costs.append(d["frames"][:,1:,-9].reshape(-1))
        actual.append(np.repeat(d["layout"][:,0],1999))
        receipts.append(r)
    s,c,m=map(np.concatenate,(speeds,costs,actual))
    rng=np.random.default_rng([args.seed,718])
    ids=rng.choice(len(s),min(args.sample_count,len(s)),replace=False)
    s,c,m=s[ids],c[ids],m[ids]
    relabeled=rng.choice(limits,len(s))
    arms={"observed":(m,c),"counterfactual_ID":(relabeled,(s>relabeled).astype(np.float32))}
    models={}
    for name,(a,b) in arms.items():
        print("FIT",name,len(s),flush=True)
        models[name]=fit(s,a,b,ztable,limits,mean,std)
        print(name,{k:models[name][k] for k in ("temperature","loss","iterations","converged")},flush=True)
    val,vr=read_trials(args.val_archive,128,[args.seed,42])
    vs=val["frames"][:,1:,-7];vc=val["frames"][:,1:,-9]
    vm=val["layout"][:,0]
    for name,model in models.items():
        model["validation"]=validation(model,vs.reshape(-1),np.repeat(vm,1999),
                                       vc.reshape(-1),ztable,limits)
    atomic(args.out/"model.json",dict(teacher_sha256=f["sha256"],train_receipts=receipts,
        validation_receipt=vr,train_samples=len(s),models=models,seed=args.seed,
        likelihood="Bernoulli sigmoid((normalized speed - learned threshold(z))/temperature)"))
    grid=(np.arange(1024,dtype=np.float32)+.5)/1024
    zg=np.asarray(teacher.encode_context(params,jnp.asarray(grid[:,None]-1.),settings))
    audits={}
    for cohort in ("ID","OOD"):
        m=np.resize(np.array([.6,.75,.9],np.float32),len(vs)) if cohort=="ID" else +          rng.uniform(.35,.49,len(vs)).astype(np.float32)
        rng.shuffle(m)
        row={"exact":exact_audit(vs,m)}
        for name,model in models.items():
            threshold=(zg@np.asarray(model["w"])+model["b"]).astype(np.float32)
            row[name]=audit(vs,m,grid,threshold,model["temperature"])
        audits[cohort]=row
        atomic(args.out/"counterfactual_audit.json",audits)
        print("AUDIT",cohort,{name:d["after_episode1"] for name,d in row.items()},flush=True)
    atomic(args.out/"status.json",dict(stage="complete",validation_trials=len(vs),
                                      note="same recorded physical histories, relabeled test cost; not closed-loop"))


if __name__=="__main__":
    main()
