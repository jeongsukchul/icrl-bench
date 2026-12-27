"""Train the posterior's own history encoder using direct-z CFM, not actor rewards."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import msgpack_restore,to_bytes

from crax_native_point import configure_paper_model
from icrl_bench.context.estimators import belief_flow as flow
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic,durable_bytes,log,restored,sha
from icrl_bench.pipelines.dark_learning import MLP


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmstart",required=True,type=Path)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--updates",type=int,default=512)
    parser.add_argument("--batch",type=int,default=4)
    args=parser.parse_args()
    folder=args.run_dir;folder.mkdir(parents=True,exist_ok=True)
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","high")
    source=json.loads((args.source/"fit.json").read_text())
    weight=args.source/"posterior.msgpack"
    if sha(weight)!=source["posterior_sha256"]:
        raise RuntimeError("Initial frozen posterior digest mismatch")
    teacher=json.loads((args.warmstart/"fit.json").read_text())
    if source["config"]["source_sha256"]!=teacher["policy_sha256"]:
        raise RuntimeError("Posterior and ASTEROID datasets differ")
    posterior=restored(weight)
    config=dict(source=str(args.warmstart),source_sha256=teacher["policy_sha256"],initial_posterior_sha256=sha(weight),
                seed=args.seed,updates=args.updates,batch=args.batch,code_size=32,particles=8,euler_steps=16,
                history_encoder_trained_by="conditional flow matching")
    atomic(folder/"config.json",config)
    if (folder/"fit.json").exists():return
    begin=perf_counter()
    rows=[msgpack_restore(Path(x["replay_path"]).read_bytes()) for x in teacher["rounds"]]
    tokens=np.concatenate([r["token"] for r in rows])
    context=np.concatenate([r["task_context"] for r in rows])
    lengths=np.concatenate([r["student"]["valid"].sum(1) for r in rows]).astype(int)
    del rows
    prefix=jax.device_put(np.pad(tokens[:,:-1],((0,0),(1,0),(0,0))))
    lengths=np.minimum(lengths,tokens.shape[1]-1)
    del tokens
    codes=flow.TaskEncoder().apply(posterior["codec"]["encoder"],context)
    targets=(codes-posterior["code_mean"])/posterior["code_std"]
    split=np.random.default_rng([args.seed,31555]).permutation(len(context))
    n_val=max(16,len(split)//5);val,train=split[:n_val],split[n_val:]
    rng=np.random.default_rng([args.seed,31556])
    params=dict(encoder=posterior["encoder"],flow=posterior["flow"])
    spectral=posterior["spectral"]
    labels={name:jax.tree.map(lambda _:name,subtree) for name,subtree in params.items()}
    optimizer=optax.multi_transform({"encoder":optax.chain(optax.clip_by_global_norm(.5),optax.adam(3e-5)),
                                       "flow":optax.chain(optax.clip_by_global_norm(1.),optax.adam(3e-4))},labels)
    state=optimizer.init(params)

    def hiddens(params,spectral,prefix,positions):
        h=net.sequence(params["encoder"],spectral,posterior["norm"],prefix)
        h=jnp.take_along_axis(h,positions[...,None],axis=1)
        return (h-posterior["history_mean"])/posterior["history_std"]
    @jax.jit
    def update(params,spectral,state,prefix,positions,target,key):
        def objective(p):
            hidden=hiddens(p,spectral,prefix,positions)
            return flow.flow_loss(p["flow"],hidden,jnp.broadcast_to(target[:,None,:],(*positions.shape,32)),key)
        loss,grad=jax.value_and_grad(objective)(params)
        changes,state=optimizer.update(grad,state,params)
        params=optax.apply_updates(params,changes)
        spectral=net.advance_spectral(params["encoder"],spectral)
        return params,spectral,state,loss
    root=jax.random.PRNGKey(args.seed)
    noise=jax.random.normal(jax.random.fold_in(root,881),(16,32))
    @jax.jit
    def validation(params,spectral,prefix,positions,target,truth):
        h=hiddens(params,spectral,prefix,positions)
        part=flow.sample_normalized(params["flow"],h,noise,16)
        decoded=MLP(20,(64,64)).apply(posterior["codec"]["decoder"],
                                      part*posterior["code_std"]+posterior["code_mean"])
        distances=jnp.linalg.norm(decoded-truth[:,None,None,:],axis=-1)
        pairwise=jnp.linalg.norm(decoded[...,None,:]-decoded[...,None,:,:],axis=-1)
        energy=distances.mean(-1)-.5*pairwise.mean((-1,-2))
        goal_distance=jnp.linalg.norm(decoded[...,:2]-truth[:,None,None,:2],axis=-1)
        goal_pairwise=jnp.linalg.norm(decoded[...,:2][...,None,:]-decoded[...,:2][...,None,:,:],axis=-1)
        goal_energy=goal_distance.mean(-1)-.5*goal_pairwise.mean((-1,-2))
        loss=flow.flow_loss(params["flow"],h,jnp.broadcast_to(target[:,None,:],(*positions.shape,32)),
                            jax.random.fold_in(root,991))
        return loss,energy.mean(),goal_energy.mean(),jnp.square(decoded.mean(-2)-truth[:,None,:]).mean()
    vp=np.linspace(0.,1.,16)[None,:]*lengths[val,None]
    vp=vp.astype(np.int32)
    def score(p,s):
        records=[]
        for i in range(0,len(val),args.batch):
            ids=val[i:i+args.batch]
            vpos=vp[i:i+args.batch]
            records.append(np.asarray(validation(p,s,prefix[ids],vpos,targets[ids],context[ids])))
        avg=np.mean(records,axis=0)
        return dict(flow_validation_loss=float(avg[0]),posterior_energy_score=float(avg[1]),
                    goal_energy_score=float(avg[2]),mean_context_mse=float(avg[3]))
    best=dict(score(params,spectral),updates=0)
    best_params,best_spectral=params,spectral
    trace=[best]
    log(folder,dict(stage="joint_posterior_validation",**best))
    for i in range(args.updates):
        ids=rng.choice(train,args.batch,replace=True)
        positions=(rng.random((args.batch,16))*(lengths[ids,None]+1)).astype(np.int32)
        positions[:,0]=0
        params,spectral,state,loss=update(params,spectral,state,prefix[ids],positions,targets[ids],jax.random.fold_in(root,i+2000))
        if (i+1)%64==0 or i+1==args.updates:
            row=dict(score(params,spectral),updates=i+1,training_loss=float(loss))
            trace.append(row);log(folder,dict(stage="joint_posterior_validation",**row))
            if row["posterior_energy_score"]<best["posterior_energy_score"]:
                best,best_params,best_spectral=row,params,spectral
    result=dict(posterior,encoder=best_params["encoder"],spectral=best_spectral,flow=best_params["flow"])
    p=folder/"posterior.msgpack";durable_bytes(p,to_bytes(result))
    atomic(folder/"fit.json",dict(completed=True,posterior_sha256=sha(p),config=config,
                                  validation=best,initial_validation=trace[0],trace=trace,seconds=perf_counter()-begin))

if __name__=="__main__":main()
