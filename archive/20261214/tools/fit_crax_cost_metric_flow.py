"""Matched FM target-coordinate ablation with the same frozen Teacher/Student.

Train three 32-dimensional FM heads from the same initialization, history
encoder and complete ID training histories: direct Teacher z, uniform scalar
coordinate, and an empirical cost-disagreement coordinate. The last is a
monotone CDF fitted ONLY on completed training speeds. Both coordinate heads
bridge back through the original Teacher encoder; no Teacher policy/critic
weights change. This isolates target geometry instead of comparing different
policies or claiming a new PPO encoder.
"""
import argparse
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

import crax_multitask_posterior as protocol_module
import run_crax_multitask_posterior as run
import run_crax_fm_scared_ip as pilot
import eval_crax_likelihood_context as ev
from crax_native_point import configure_paper_model
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, sha
from icrl_bench.context.estimators.native_direct_z import Velocity, decode, samples
from icrl_bench.inference.evidence.likelihood_context import (
    cost_metric_knots, metric_code, metric_multiplier, weighted_crps, uniform_particles,
)
from icrl_bench.envs.crax.velocity_trial import PAPER_TRAIN_LIMITS


ARMS=("direct_z","scalar_coord","cost_metric")
BLOCK=100
PREFIX_STRIDE=20


def read_trials(path, count, seed):
    with np.load(path,allow_pickle=False) as data:
        n=len(data["layout"])
        if count > n or count % pilot.FM_BATCH:
            raise ValueError("Require a complete number of history batches")
        ids=np.sort(np.random.default_rng(seed).choice(n,count,replace=False))
        values={k:data[k][ids] for k in ("frames","evidence","valid","layout","seeds")}
    m=values["layout"][:,0]
    if not np.isclose(m[:,None],np.asarray(PAPER_TRAIN_LIMITS)[None,:],rtol=0.,atol=1e-6).any(1).all():
        raise RuntimeError("Found nontraining task in archive")
    x,v=values["frames"],values["valid"]
    if x.shape!=(count,2000,33) or values["evidence"].shape!=(count,2000,8) or not v.all():
        raise RuntimeError("Expected complete training trials with pre-action frames")
    # Frame t carries cost and the completed, pre-reset speed from t-1.
    s=x[:,1:,-7]
    cost=x[:,1:,-9]
    mismatch=((s>m[:,None])!=(cost>0.))&(np.abs(s-m[:,None])>2e-6)
    if mismatch.any():
        raise RuntimeError("Archive cost does not match the registered velocity rule")
    # Check that the retained evidence is causal, not a final-trial summary.
    lo=np.maximum(0.,np.maximum.accumulate(np.where(cost==0.,s,0.),axis=1))
    hi=np.minimum(2.,np.minimum.accumulate(np.where(cost>0.,s,2.),axis=1))
    np.testing.assert_allclose(values["evidence"][:,1:,0],lo,atol=2e-6,rtol=1e-6)
    np.testing.assert_allclose(values["evidence"][:,1:,1],hi,atol=2e-6,rtol=1e-6)
    if np.any(values["evidence"][:,0,4:6]):
        raise RuntimeError("Nonempty initial history")
    return values,{k: v for k,v in dict(path=str(path),sha256=sha(path),trials=count,
                    source_indices=ids.tolist(),unique_limits=np.unique(m).tolist(),
                    completed_speed_labels=int(s.size)).items()}


def features(model, values):
    positions=jnp.arange(0,values["frames"].shape[1],PREFIX_STRIDE)
    @jax.jit
    def block(x,e):
        h=net.sequence(model["params"]["encoder"],model["spectral"],model["stats"]["norm"],
                       x,attention="xla_block",rematerialize=False)
        return protocol_module.condition("fm",h[:,positions],e[:,positions])
    rows=[]
    for first in range(0,len(values["valid"]),pilot.FM_BATCH):
        sl=slice(first,first+pilot.FM_BATCH)
        rows.append(np.asarray(block(jnp.asarray(values["frames"][sl]),
                                     jnp.asarray(values["evidence"][sl]))))
        if (first//pilot.FM_BATCH)%8==0:
            print("features",first+pilot.FM_BATCH,"/",len(values["valid"]),flush=True)
    h=np.concatenate(rows)
    m=np.broadcast_to(values["layout"][:,0,None],h.shape[:2])
    return h.reshape(-1,h.shape[-1]),m.reshape(-1)


@jax.jit
def head_diagnostics(model, x, actual, rng, w,b,metric):
    n=32
    noise=jax.random.normal(rng,(len(x),n,model["stats"]["z_mean"].size))
    z,_=decode(samples(model["params"],"fm",x,noise,pilot.NFE),model["stats"])
    m=z@w+b if metric is None else metric_multiplier(z,*metric)
    mean=m.mean(-1)
    lo,hi=jnp.quantile(m,.05,axis=-1),jnp.quantile(m,.95,axis=-1)
    return dict(mae=jnp.abs(mean-actual).mean(),bias=(mean-actual).mean(),
                crps=weighted_crps(uniform_particles(m),actual).mean(),
                span=(m.max(-1)-m.min(-1)).mean(),
                coverage90=((actual>=lo)&(actual<=hi)).mean())


def validate_head(model,x,actual,rng,w,b,metric):
    return {k:float(v) for k,v in head_diagnostics(model,x,actual,rng,w,b,metric).items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--decoder",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train-archives",nargs="+",type=Path,required=True)
    p.add_argument("--val-archive",type=Path,required=True)
    p.add_argument("--train-trials-per-archive",type=int,default=256)
    p.add_argument("--val-trials",type=int,default=128)
    p.add_argument("--updates",type=int,default=4000)
    p.add_argument("--batch",type=int,default=1024)
    p.add_argument("--seed",type=int,default=46)
    p.add_argument("--eval-seed",type=int,default=20269977)
    p.add_argument("--eval-worlds",type=int,default=32)
    p.add_argument("--eval-modes",nargs="+",choices=ev.MODES,default=["projected_risk","corrected_risk"])
    args=p.parse_args()
    if args.updates%BLOCK or min(args.updates,args.batch,args.train_trials_per_archive,args.val_trials)<1:
        p.error("Use positive budgets and an integer number of optimization blocks")
    if jax.default_backend()!="gpu" or jax.local_device_count()!=1:
        raise RuntimeError("Exactly one visible GPU required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","highest")
    args.out.mkdir(parents=True,exist_ok=False)
    params,settings,model,policy,w,b=ev.load_state(args)
    protocol=protocol_module.Protocol("halfcheetah",10,200)
    train_rows,receipts=[],[]
    for i,path in enumerate(args.train_archives):
        v,r=read_trials(path,args.train_trials_per_archive,[args.seed,41,i])
        train_rows.append(v);receipts.append(r)
    train={k:np.concatenate([v[k] for v in train_rows]) for k in train_rows[0]}
    del train_rows
    val,vr=read_trials(args.val_archive,args.val_trials,[args.seed,42])
    train_keys={tuple(x) for x in train["seeds"]}
    if len(train_keys)!=len(train["seeds"]) or train_keys.intersection(map(tuple,val["seeds"])):
        raise RuntimeError("Training and validation worlds are not independent")
    cost=cost_metric_knots(train["frames"][:,1:,-7])
    linear=(jnp.array([0.,1.]),jnp.array([0.,1.]))
    metric={"direct_z":None,"scalar_coord":linear,"cost_metric":cost}
    grid=jnp.linspace(0.,1.,1001)
    bridge_error={}
    for arm,knots in metric.items():
        if knots is not None:
            bridge_error[arm]=float(jnp.max(jnp.abs(metric_multiplier(
                metric_code(grid,*knots,settings.code_size),*knots)-grid)))
            if bridge_error[arm]>1e-5:
                raise RuntimeError("Cost coordinate does not preserve original Teacher input")
    # Geometric contrast on physical training values only; no OOD-dependent fit.
    m_train=jnp.asarray(PAPER_TRAIN_LIMITS)
    reference_distance=jnp.abs(jnp.interp(m_train,*cost)[:,None]-jnp.interp(m_train,*cost)[None,:])
    old_z=teacher.encode_context(params,m_train[:,None]-1.,settings)
    old_dist=jnp.sqrt(jnp.mean(jnp.square(old_z[:,None,:]-old_z[None,:,:]),-1))
    target_geom=2.*reference_distance
    scale=jnp.sum(old_dist*target_geom)/jnp.maximum(jnp.sum(old_dist**2),1e-8)
    geometry=dict(old_rms_distance_rmse_after_scale=float(jnp.sqrt(jnp.mean((scale*old_dist-target_geom)**2))),
                  cost_metric_reference="75% empirical training speed density, 25% uniform",
                  uniform_coordinate_rmse=float(jnp.sqrt(jnp.mean((2.*jnp.abs(
                      m_train[:,None]-m_train[None,:])-target_geom)**2))),
                  cost_coordinate_rmse=float(jnp.sqrt(jnp.mean((jnp.sqrt(jnp.mean(jnp.square(
                      metric_code(m_train,*cost,settings.code_size)[:,None,:]-
                      metric_code(m_train,*cost,settings.code_size)[None,:,:]),-1))-target_geom)**2))))
    atomic(args.out/"config.json",dict(seed=args.seed,teacher_sha256=sha(args.source/"teacher.msgpack"),
        common_model_sha256=sha(args.checkpoint),train_receipts=receipts,val_receipt=vr,
        train_trials=len(train["valid"]),val_trials=len(val["valid"]),
        prefix_stride=PREFIX_STRIDE,nfe=pilot.NFE,updates_per_arm=args.updates,batch=args.batch,
        presentations_per_arm=args.updates*args.batch,architecture="identical 32D flow heads, same frozen history encoder",
        coordinate_bridge_max_abs_error=bridge_error,geometry=geometry,device=str(jax.devices()[0]),
        no_new_training_interactions=True,eval_seed=args.eval_seed,eval_worlds=args.eval_worlds,
        cost_metric_grid=np.asarray(cost[0]).tolist(),cost_metric_cdf=np.asarray(cost[1]).tolist()))
    atomic(args.out/"status.json",dict(stage="extracting_train_features"))
    x,m=features(model,train)
    atomic(args.out/"status.json",dict(stage="extracting_validation_features"))
    vx,vm=features(model,val)
    # Precomputed histories remain identical for all three target arms.
    with (args.out/"prefixes.npz").open("wb") as f:
        np.savez_compressed(f,train_x=x,train_m=m,val_x=vx,val_m=vm)
    del train,val
    x,m=jnp.asarray(x),jnp.asarray(m)
    vx,vm=jnp.asarray(vx),jnp.asarray(vm)
    d=settings.code_size
    target={arm:teacher.encode_context(params,m[:,None]-1.,settings) if knots is None
            else metric_code(m,*knots,d) for arm,knots in metric.items()}
    init=Velocity(d).init(protocol_module.key(args.seed,712),jnp.zeros(d),jnp.zeros(1),jnp.zeros(x.shape[-1]))
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(3e-4,weight_decay=1e-5))
    states={}
    for arm,y in target.items():
        mean,std=y.mean(0),jnp.maximum(y.std(0),.05)
        states[arm]=dict(head=init,opt=opt.init(init),mean=mean,std=std,y=(y-mean)/std)

    @jax.jit
    def block(head,state,y,start):
        def step(carry,number):
            head,state=carry
            idx_key,noise_key,time_key=jax.random.split(protocol_module.key(args.seed,713,number),3)
            ids=jax.random.randint(idx_key,(args.batch,),0,len(x))
            z=y[ids]
            t=jax.random.uniform(time_key,(args.batch,1))
            noise=jax.random.normal(noise_key,z.shape)
            def loss(p):
                pred=Velocity(d).apply(p,(1.-t)*noise+t*z,t,x[ids])
                return jnp.square(pred-z+noise).mean()
            value,g=jax.value_and_grad(loss)(head)
            update,state=opt.update(g,state,head)
            return (optax.apply_updates(head,update),state),value
        return jax.lax.scan(step,(head,state),start+jnp.arange(BLOCK))

    def assemble(arm):
        a=states[arm]
        return dict(model,params=dict(model["params"],head=a["head"]),
                    stats=dict(model["stats"],z_mean=a["mean"],z_std=a["std"]))

    vali=np.sort(np.random.default_rng([args.seed,43]).choice(len(vm),min(2048,len(vm)),replace=False))
    training=[]
    begin=perf_counter()
    for start in range(0,args.updates,BLOCK):
        losses={}
        for arm in ARMS:
            a=states[arm]
            (a["head"],a["opt"]),loss=block(a["head"],a["opt"],a["y"],jnp.int32(start))
            losses[arm]=float(loss.mean())
        if not np.isfinite(list(losses.values())).all():
            raise RuntimeError("Nonfinite FM training")
        row=dict(updates=start+BLOCK,loss=losses,seconds=perf_counter()-begin)
        if (start+BLOCK)%500==0 or start+BLOCK==args.updates:
            row["validation"]={a:validate_head(assemble(a),vx[vali],vm[vali],
                protocol_module.key(args.seed,714),w,b,metric[a]) for a in ARMS}
        training.append(row)
        atomic(args.out/"training.json",training)
        atomic(args.out/"status.json",dict(stage="training",**row))
        print("TRAIN",row,flush=True)
    models={}
    for arm in ARMS:
        folder=args.out/arm
        folder.mkdir()
        fitted=assemble(arm)
        path=folder/"fm.msgpack"
        durable_bytes(path,to_bytes(fitted))
        knots=metric[arm]
        atomic(folder/"receipt.json",dict(sha256=sha(path),updates=args.updates,
            coordinate=None if knots is None else dict(grid=np.asarray(knots[0]).tolist(),
                                                       cdf=np.asarray(knots[1]).tolist())))
        models[arm]=fitted
    atomic(args.out/"status.json",dict(stage="common_history_audit"))
    histories=ev.teacher_histories(protocol,settings,params,args.eval_seed,args.eval_worlds)
    audits={}
    for arm in ARMS:
        audit=ev.make_common_audit(protocol,pilot.NFE,w,b,metric=metric[arm])
        audits[arm]={c:audit(models[arm],history,args.eval_seed) for c,history in histories.items()}
        atomic(args.out/"posterior_audit.json",audits)
        print("AUDIT",arm,{c:{k:v["identified_after_episode1"][k] for k in (
            "raw_mean_error","raw_crps","raw_coverage90","corrected_mean_error","importance_ess")}
            for c,v in audits[arm].items()},flush=True)
    del histories
    results={}
    designs={c:run.common_design(protocol,c,args.eval_worlds,args.eval_seed) for c in ("ID","OOD")}
    for arm in ARMS:
        collect=ev.make_collector(protocol,settings,pilot.NFE,metric=metric[arm])
        for mode in args.eval_modes:
            name=arm+"/"+mode
            results[name]={}
            for cohort,(design,key) in designs.items():
                atomic(args.out/"status.json",dict(stage="evaluating",name=name,cohort=cohort))
                start=perf_counter()
                events,trace=collect(models[arm],policy,params,*design,key,w,b,
                                     jnp.int32(ev.MODES.index(mode)),jnp.asarray(False))
                jax.block_until_ready(events)
                metrics=run.all_analysis(protocol,events,design)
                row=dict(metrics=metrics,diagnostics=ev.summarize_trace(trace,protocol),seconds=perf_counter()-start)
                results[name][cohort]=row
                atomic(args.out/"results.json",results)
                print("EVAL",name,cohort,{k:metrics[k] for k in ("trial_return","cost","violation")},flush=True)
    atomic(args.out/"status.json",dict(stage="complete",updates_per_arm=args.updates,
                                      rows=sum(map(len,results.values()))))


if __name__=="__main__":
    main()
