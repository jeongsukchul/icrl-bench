"""Negative-evidence compatibility for coherent continuous FM proposals.

Before the first goal, retain a hypothesis for a fixed number of actions.
At refresh, optionally reject samples whose decoded reward location is
inconsistent with previous *public* no-reward positions. Same FM weights,
candidate count, first draws, refresh schedule and actor in the controls.
After the first reward, both arms use the same FM1 step sampler.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import configure_paper_model
from run_crax_native_direct_z import Collector,load_teacher,read_archive,split_tasks
from run_crax_native_posterior_ppo import evaluate,metrics
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic,log,restored,sha

GRID=24
POINTS=np.stack(np.meshgrid(*[np.linspace(-1+1/GRID,1-1/GRID,GRID,dtype=np.float32)]*2,indexing="ij"),-1).reshape(-1,2)


def indices(xy):
    ij=np.clip(np.floor((xy+1.)*.5*GRID).astype(np.int32),0,GRID-1)
    return ij[...,0]*GRID+ij[...,1]


class CoverageMemory:
    def __init__(self,worlds):
        self.visited=np.zeros((worlds,len(POINTS)),bool)
        self.t=0

    def append(self,x,active):
        xy=x[:,12:14]
        negative=active & (self.t>0) & (x[:,28]<=0.) & (x[:,32]==0.) & (np.abs(xy)<=1.).all(1)
        lane=np.flatnonzero(negative)
        self.visited[lane,indices(xy[lane])]=True
        self.t+=1
        return np.concatenate((x,self.visited.astype(np.float32)),-1)


class RiskMemory(CoverageMemory):
    """Observed contact frequencies at public positions, not a hidden map."""
    def __init__(self,worlds):
        super().__init__(worlds)
        self.count=np.zeros_like(self.visited,np.float32)
        self.contacts=self.count.copy()
        self.initial=None

    def append(self,x,active):
        if self.initial is None:
            self.initial=x[:,:teacher.OBSERVATION_SIZE].copy()
        xy=x[:,12:14]
        valid=active & (self.t>0) & (np.abs(xy)<=1.).all(1)
        lane=np.flatnonzero(valid);cell=indices(xy[lane])
        self.count[lane,cell]+=1
        self.contacts[lane,cell]+=(x[lane,29]>0.)
        result=super().append(x,active)
        empirical=self.contacts/np.maximum(self.count,1.)
        return np.concatenate((result,empirical,self.initial),-1)


def calibrate(args,tp,settings):
    data,receipt=read_archive([args.archive],tp,settings,evidence=True)
    split=split_tasks(data,8,20265003)
    tr,te=split["train"],split["test"]
    z=data["z"];goal=data["context"][:,:2]
    X=np.concatenate((z,np.ones((len(z),1),np.float32)),-1)
    w=np.linalg.solve(X[tr].T@X[tr]+.001*np.eye(X.shape[-1]),X[tr].T@goal[tr])
    decoded=X@w
    # Same quantized observation representation as deployment. Calibrate
    # conservatively on the *true* teacher codes in training tasks only.
    nearest=[]
    for i in range(len(z)):
        x=data["x"][i]
        keep=data["valid"][i] & ~data["seen"][i] & (np.arange(len(x))>0) & (x[:,28]<=0.)
        xy=x[keep,12:14]
        xy=xy[(np.abs(xy)<=1.).all(1)]
        loc=POINTS[np.unique(indices(xy))]
        nearest.append(np.linalg.norm(loc-decoded[i],axis=-1).min() if len(loc) else np.inf)
    nearest=np.asarray(nearest)
    tau=float(np.quantile(nearest[tr][np.isfinite(nearest[tr])],.1))
    report=dict(weights=w.tolist(),grid=GRID,false_reject_quantile=.1,min_distance_threshold=tau,
                train_tasks=len(tr),test_tasks=len(te),
                train_true_code_rejection=float((nearest[tr]<tau).mean()),
                test_true_code_rejection=float((nearest[te]<tau).mean()),
                heldout_goal_l2=float(np.linalg.norm(decoded[te]-goal[te],axis=-1).mean()),
                train_min_distance_quantiles=np.quantile(nearest[tr][np.isfinite(nearest[tr])],[.05,.1,.25,.5,.75,.9]).tolist(),
                train_seeds=data["seed"][tr].tolist(),archive_sha256=[a["sha256"] for a in receipt])
    atomic(args.calibration,report)
    return report


def make_actor(settings,w,tau,particles,nfe,hold,mode,student=False,dynamics=None,risk_radius=None,contact_refresh=False,posterior_method="fm",rma_noise_std=None):
    points=jnp.asarray(POINTS)
    def draw(params,h,noise):
        z=adapter.samples(params,posterior_method,h,noise,nfe)
        return z + rma_noise_std*noise if posterior_method=="nominal" else z
    if mode=="coverage_cost":
        from icrl_bench.inference.evidence.native_public_dynamics import Displacement
        dyn=Displacement()
    @partial(jax.jit,donate_argnums=(4,))
    def act(model,params,x,previous_z,cache,t,sk,ak,active,prior_condition):
        features=x[:,:adapter.FRAME_SIZE+adapter.EVIDENCE_SIZE]
        h,cache=net.cached_sequence(model["params"]["encoder"],model["spectral"],model["stats"]["norm"],
                                     features[...,:adapter.FRAME_SIZE],cache,t)
        h=adapter.condition(h,features)
        prior_condition=jnp.where(t==0,h,prior_condition)
        seen=features[:,32]>0.
        if mode=="prior_coverage":
            h=jnp.where(seen[:,None],h,prior_condition)
        age=jnp.rint(features[:,25]*adapter.HORIZON).astype(jnp.int32)
        contact_event=(features[:,29]>0.) & ~seen if contact_refresh else jnp.zeros_like(seen)
        refresh=active & (seen | (age%hold==0) | contact_event)
        searching=refresh & ~seen
        first_noise=jax.random.normal(sk,(len(x),1,settings.code_size))
        def multiple():
            other=jax.random.normal(jax.random.fold_in(sk,37),(len(x),particles-1,settings.code_size))
            noise=jnp.concatenate((first_noise,other),1)
            z,clip=adapter.decode(draw(model["params"],h,noise),model["stats"])
            goal=z@w[:-1]+w[-1]
            d=jnp.square(goal[...,None,:]-points[None,None,:,:]).sum(-1)
            base=adapter.FRAME_SIZE+adapter.EVIDENCE_SIZE
            visited=x[:,None,base:base+len(POINTS)]>0.
            nearest=jnp.sqrt(jnp.min(jnp.where(visited,d,jnp.inf),-1))
            compatible=nearest>=tau
            # Reject only inconsistent proposals; retain their original random
            # order, not a farthest-goal optimizer. If none is compatible,
            # use the least contradicted sample. No hidden goal information.
            idx=jnp.where(compatible.any(1),jnp.argmax(compatible,axis=1),jnp.argmax(nearest,axis=1))
            risk_rejected=jnp.int32(0)
            risk_changed=jnp.int32(0)
            if mode=="coverage_cost":
                old_idx=idx
                # Score the *same actual noise draw* each candidate would
                # execute. No learned Student Q, and no speculative native
                # rollouts or private hazard coordinates.
                p=jnp.broadcast_to(features[:,None,:teacher.PUBLIC_SIZE],(*z.shape[:2],teacher.PUBLIC_SIZE))
                m,ls=teacher.action_from_code(params,p,z,settings)
                motor_noise=jax.random.normal(ak,(len(x),2))
                a=jnp.tanh(m+jnp.exp(ls)*motor_noise[:,None])
                current=jnp.where((age==0)[:,None],x[:,-teacher.OBSERVATION_SIZE:],
                                      features[:,:teacher.OBSERVATION_SIZE])
                current=jnp.broadcast_to(current[:,None,:],(*z.shape[:2],teacher.OBSERVATION_SIZE))
                following=current[...,12:14]+dyn.apply(dynamics,current,a)
                distance=jnp.square(following[...,None,:]-points[None,None,:,:]).sum(-1)
                frequency=x[:,None,base+len(POINTS):base+2*len(POINTS)]
                risk=jnp.max(frequency*jnp.exp(-distance/(2.*risk_radius**2)),axis=-1)
                acceptable=compatible & (risk<.5)
                # If goal-compatible proposals exist but all predict a known
                # contact, choose the least empirical exposure among those.
                # If every goal is contradicted, preserve the original
                # least-contradicted fallback rather than null actions.
                low_risk=jnp.argmin(jnp.where(compatible,risk,jnp.inf),axis=1)
                idx=jnp.where(acceptable.any(1),jnp.argmax(acceptable,axis=1),
                    jnp.where(compatible.any(1),low_risk,idx))
                risk_rejected=jnp.sum(searching & (risk[:,0]>=.5))
                risk_changed=jnp.sum(searching & (idx!=old_idx))
            idx=jnp.where(searching,idx,0) if mode in ("coverage","prior_coverage","coverage_cost") else jnp.zeros(len(x),jnp.int32)
            lanes=jnp.arange(len(x))
            return z[lanes,idx],clip[lanes,idx],idx,jnp.sum(searching & ~compatible[:,0]),risk_rejected,risk_changed
        def single():
            z,clip=adapter.decode(draw(model["params"],h,first_noise),model["stats"])
            return z[:,0],clip[:,0],jnp.zeros(len(x),jnp.int32),jnp.int32(0),jnp.int32(0),jnp.int32(0)
        candidate,clipped,idx,rejected,risk_rejected,risk_changed=jax.lax.cond(jnp.any(refresh),
            lambda:jax.lax.cond(jnp.any(searching),multiple,single),
            lambda:(previous_z,jnp.zeros(len(x),jnp.float32),jnp.zeros(len(x),jnp.int32),jnp.int32(0),jnp.int32(0),jnp.int32(0)))
        z=jnp.where(refresh[:,None],candidate,previous_z)
        if student:
            from icrl_bench.learners.ppo.native_posterior_ppo import public
            p=public(features)
        else:
            p=features[:,:teacher.PUBLIC_SIZE]
        mean,ls=teacher.action_from_code(params,p,z,settings)
        raw=mean+jnp.exp(ls)*jax.random.normal(ak,mean.shape)
        return jnp.tanh(raw),z,jnp.where(refresh,clipped,0.),cache,jnp.sum(idx!=0),rejected,jnp.sum(searching),prior_condition,risk_rejected,risk_changed
    counts=np.zeros(5,np.int64)
    prior_condition=None
    def wrapped(*args):
        nonlocal prior_condition
        if int(args[5])==0 or prior_condition is None:
            prior_condition=jnp.zeros((len(args[2]),net.WIDTH+adapter.EVIDENCE_SIZE),jnp.float32)
        a,z,clip,cache,selected,rejected,searches,prior_condition,risk_rejected,risk_changed=act(*args,prior_condition)
        counts[:]+=np.asarray([selected,rejected,searches,risk_rejected,risk_changed],np.int64)
        return a,z,clip,cache
    return wrapped,counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True);p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True);p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--mode",choices=("random","coverage","prior_coverage","coverage_cost"),required=True)
    p.add_argument("--student-dir",type=Path,help="Optional fitted copy of the Teacher actor, exact same posterior")
    p.add_argument("--rma-noise-std",type=float,help="Validation-calibrated fixed isotropic standard-z noise for the deterministic RMA control")
    p.add_argument("--dynamics",type=Path,help="Verified public one-step position model")
    p.add_argument("--refresh-on-contact",action="store_true",help="Reconsider held pre-goal latent on observed cost")
    p.add_argument("--particles",type=int,default=16);p.add_argument("--nfe",type=int,default=16)
    p.add_argument("--hold",type=int,default=8)
    p.add_argument("--seed",type=int,default=20265010);p.add_argument("--worlds",type=int,default=32)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--cohorts",nargs="+",choices=("ID","OOD"),default=["ID","OOD"])
    args=p.parse_args()
    jax.config.update("jax_default_matmul_precision","highest");configure_paper_model()
    tp,settings,digest=load_teacher(args.teacher)
    fit=json.loads((args.model_dir/"fit.json").read_text())
    method=fit["method"]
    noisy_rma=method=="nominal" and args.rma_noise_std is not None and np.isfinite(args.rma_noise_std) and args.rma_noise_std>0.
    if (not (method in ("fm","gaussian") or noisy_rma) or not fit.get("evidence_memory")
        or fit["teacher_sha256"]!=digest or sha(args.model_dir/"adapter.msgpack")!=fit["adapter_sha256"]):
        raise RuntimeError("Need a verified event-conditioned posterior or validation-calibrated noisy RMA")
    if method!="nominal" and args.rma_noise_std is not None:
        raise ValueError("Fixed RMA noise is only for the deterministic RMA checkpoint")
    model=restored(args.model_dir/"adapter.msgpack")
    policy_sha=digest
    if args.student_dir:
        student_fit=json.loads((args.student_dir/"fit.json").read_text())
        if (student_fit["adapter_sha256"]!=fit["adapter_sha256"] or student_fit["teacher_sha256"]!=digest
            or sha(args.student_dir/"policy.msgpack")!=student_fit["policy_sha256"]):
            raise RuntimeError("Student policy provenance mismatch")
        tp=restored(args.student_dir/"policy.msgpack")
        policy_sha=student_fit["policy_sha256"]
    if args.student_dir and not args.calibration.exists():
        raise RuntimeError("Use the frozen original Teacher calibration")
    cal=json.loads(args.calibration.read_text()) if args.calibration.exists() else calibrate(args,tp,settings)
    args.run_dir.mkdir(parents=True,exist_ok=True)
    dynamics=None;radius=None;dyn_sha=None
    if args.mode=="coverage_cost":
        if args.dynamics is None or args.student_dir:
            raise ValueError("Cost exposure ablation needs original Teacher and public dynamics")
        receipt=json.loads((args.dynamics/"result.json").read_text())
        dyn_sha=sha(args.dynamics/"model.msgpack")
        if receipt["teacher_sha256"]!=digest or receipt["checkpoint_sha256"]!=dyn_sha:
            raise RuntimeError("Public dynamics provenance mismatch")
        dynamics=restored(args.dynamics/"model.msgpack")
        radius=max(float(receipt["test"]["p95_l2"]),np.sqrt(2.)/GRID)
    memories=[]
    def memory_factory(worlds):
        memory=(RiskMemory if args.mode=="coverage_cost" else CoverageMemory)(worlds)
        memories.append(memory)
        return memory
    collector=Collector(fit["method"],args.nfe,settings,"step",True,True,extra_memory_factory=memory_factory)
    collector.act,counts=make_actor(settings,jnp.asarray(cal["weights"],jnp.float32),
          cal["min_distance_threshold"],args.particles,args.nfe,args.hold,args.mode,bool(args.student_dir),dynamics,radius,args.refresh_on_contact,fit["method"],args.rma_noise_std)
    config=dict(mode=args.mode,posterior_method=fit["method"],rma_noise_std_standardized=args.rma_noise_std,teacher_sha256=digest,policy_sha256=policy_sha,adapted_actor=bool(args.student_dir),adapter_sha256=fit["adapter_sha256"],
                calibration_sha256=sha(args.calibration),particles=args.particles,nfe=args.nfe,
                hold_before_goal=args.hold,refresh_after_goal="step",seed=args.seed,worlds=args.worlds,batch=args.batch,
                train_goal_probe=True,public_negative_evidence=True,student_q=False,public_dynamics_sha256=dyn_sha,
                contact_risk_radius=radius,contact_risk_threshold=.5 if dynamics is not None else None,
                refresh_on_contact=args.refresh_on_contact)
    atomic(args.run_dir/"config.json",config)
    try:
        for cohort in args.cohorts:
            counts[:]=0
            memories.clear()
            out=evaluate(collector,model,tp,args.seed,cohort,args.worlds,args.batch)
            out.update(evaluation_protocol=dict(**config,cohort=cohort),candidate_selection_counts=dict(
                nonfirst_selected=int(counts[0]),first_rejected=int(counts[1]),refreshes=int(counts[2]),
                first_contact_risk=int(counts[3]),selection_changed_by_cost=int(counts[4])),
                pre_goal_unique_negative_cells=float(np.concatenate([m.visited.sum(1) for m in memories]).mean()))
            atomic(args.run_dir/f"{cohort.lower()}_results.json",out)
            log(args.run_dir,dict(stage="evaluation_complete",cohort=cohort,**metrics(out),seconds=out["seconds"]))
    finally:
        collector.close()


if __name__=="__main__":main()
