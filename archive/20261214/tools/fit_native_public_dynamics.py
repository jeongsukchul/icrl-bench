"""Fit actual next public position from observed sensor state and action.

Within-episode transitions and released soft-reset boundary cases are
treated separately. The known initial public pose is used at a reset;
no true task layout or hidden simulator state is input to the predictor.
"""
import argparse
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

from run_crax_native_direct_z import load_teacher,read_archive,split_tasks
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.inference.evidence import native_public_dynamics as model
from icrl_bench.context.estimators import native_direct_z as direct
from icrl_bench.artifacts import atomic,durable_bytes,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True);p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12);p.add_argument("--batch",type=int,default=1024)
    args=p.parse_args();args.run_dir.mkdir(parents=True,exist_ok=True)
    jax.config.update("jax_default_matmul_precision","highest")
    tp,settings,digest=load_teacher(args.teacher)
    # Reuse exact task-seed split but train on raw observed transitions.
    data,receipt=read_archive([args.archive],tp,settings)
    split=split_tasks(data,8,20265003)
    names={int(data["seed"][i]):k for k,idx in split.items() for i in idx}
    rows={k:[] for k in split}
    scale=np.asarray(teacher.OBS_SCALE,np.float32)
    for path in sorted(args.archive.glob("belief-data-*.npz")):
        with np.load(path,allow_pickle=False) as f:
            token,valid=f["token"],f["valid"]
            boundary=np.pad((token[:,:-1,51]>0)&valid[:,:-1],((0,0),(1,0)))
            # The pinned native wrapper reinitializes the same world state at
            # inner reset. At a stale terminal-frame boundary the trial's
            # recorded initial public observation is the actual reset pose.
            obs=np.where(boundary[...,None],token[:,0,None,:23],token[...,:23])
            x=np.clip(obs/scale,-10.,10.)
            y=(token[...,40:42]-obs[...,12:14])/1.5 # post obs begins at28
            for j,s in enumerate(f["native_seeds"]):
                mask=valid[j]
                rows[names[int(s)]].append(np.concatenate((x[j,mask],token[j,mask,24:26],y[j,mask],
                         boundary[j,mask,None]),-1).astype(np.float32))
    rows={k:np.concatenate(v) for k,v in rows.items()}
    net=model.Displacement();params=net.init(jax.random.PRNGKey(419),jnp.zeros((1,23)),jnp.zeros((1,2)))
    opt=optax.adamw(.001,weight_decay=1e-5);state=opt.init(params)
    @jax.jit
    def update(p,s,x,mask):
        def loss(p):
            d=net.apply(p,x[:,:23],x[:,23:25])-x[:,25:27]
            return jnp.sum(jnp.where(mask,jnp.square(d).sum(-1),0.))/jnp.maximum(mask.sum(),1.)
        loss,g=jax.value_and_grad(loss)(p);delta,s=opt.update(g,s,p)
        return optax.apply_updates(p,delta),s,loss
    @jax.jit
    def predict(p,x):
        return net.apply(p,x[:,:23],x[:,23:25])
    def test(p,x):
        parts=[]
        for start in range(0,len(x),8192):
            part=x[start:start+8192]
            parts.append(np.asarray(predict(p,part))-part[:,25:27])
        d=np.linalg.norm(np.concatenate(parts),axis=-1)
        return dict(mean_l2=float(d.mean()),p95_l2=float(np.quantile(d,.95)),
                    stationary_baseline_mean=float(np.linalg.norm(x[:,25:27],axis=-1).mean()),
                    reset_mean_l2=float(d[x[:,-1]>0].mean()),within_mean_l2=float(d[x[:,-1]==0].mean()),steps=len(x))
    best=float("inf");best_params=params;curve=[];tic=perf_counter()
    for epoch in range(1,args.epochs+1):
        order=np.random.default_rng([42,epoch]).permutation(len(rows["train"]))
        losses=[]
        for start in range(0,len(order),args.batch):
            idx=order[start:start+args.batch];mask=np.arange(args.batch)<len(idx)
            idx=np.pad(idx,(0,args.batch-len(idx)),mode="edge")
            params,state,loss=update(params,state,rows["train"][idx],mask);losses.append(float(loss))
        val=test(params,rows["validation"])
        if val["mean_l2"]<best:best=val["mean_l2"];best_params=params;best_epoch=epoch
        curve.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation=val))
    path=args.run_dir/"model.msgpack";durable_bytes(path,to_bytes(best_params))
    result=dict(teacher_sha256=digest,checkpoint_sha256=sha(path),best_epoch=best_epoch,
        test=test(best_params,rows["test"]),selection="heldout map-disjoint next-position L2",
        archive_sha256=[r["sha256"] for r in receipt],seconds=perf_counter()-tic,curve=curve)
    atomic(args.run_dir/"result.json",result)
    print("test",result["test"],"seconds",result["seconds"],flush=True)


if __name__=="__main__":main()
