"""Fit a frozen task codec and conditional direct-z flow on fresh ASTEROID histories."""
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


def features(model,receipt):
    contexts,history,owner,depth=[],[],[],[]
    @jax.jit
    def infer(prefix):
        return net.sequence(model["params"]["encoder"],model["spectral"],model["norm"],prefix)
    index=0
    for row in receipt["rounds"]:
        path=Path(row["replay_path"])
        if sha(path)!=row["replay_sha256"]:
            raise RuntimeError("ASTEROID context data changed")
        raw=msgpack_restore(path.read_bytes())
        tokens=raw["token"]
        valid=raw["student"]["valid"]
        layouts=np.asarray(raw["task_context"],np.float32)
        for start in range(0,len(tokens),4):
            sl=slice(start,start+4)
            # Causality: position h sees only strictly previous Student transitions.
            size=max(1,int(valid[sl].sum(1).max())+1)
            length=min(tokens.shape[1],1<<(size-1).bit_length())
            prefix=np.pad(tokens[sl,:length-1],((0,0),(1,0),(0,0)))
            hidden=np.asarray(infer(prefix))
            for i,(h,mask,ctx) in enumerate(zip(hidden,valid[sl],layouts[sl],strict=True)):
                n=int(mask.sum())
                available=min(n+1,len(h))
                # Keep a BOS example for every world, including zero-history tasks.
                positions=np.unique(np.r_[0,np.arange(8,available,8),available-1]).astype(int)
                history.append(h[positions])
                context_index=len(contexts)
                contexts.append(ctx)
                owner.extend([context_index]*len(positions))
                depth.extend(positions.tolist())
    return np.stack(contexts),np.concatenate(history),np.asarray(owner),np.asarray(depth)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmstart",required=True,type=Path)
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--codec-updates",type=int,default=2000)
    p.add_argument("--flow-updates",type=int,default=5000)
    args=p.parse_args()
    folder=args.run_dir;folder.mkdir(parents=True,exist_ok=True)
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision","high")
    source=args.warmstart/"policy.msgpack"
    receipt=json.loads((args.warmstart/"fit.json").read_text())
    if not receipt["completed"] or sha(source)!=receipt["policy_sha256"]:
        raise RuntimeError("Invalid warmstart policy")
    config=dict(source=str(args.warmstart),source_sha256=sha(source),seed=args.seed,codec_updates=args.codec_updates,
                flow_updates=args.flow_updates,code_size=flow.CODE_SIZE,particles=8,euler_steps=16)
    atomic(folder/"config.json",config)
    if (folder/"fit.json").exists(): return
    begin=perf_counter()
    model=restored(source)
    cache=folder/"features.npz"
    if cache.exists():
        with np.load(cache) as d: contexts,history,owner,depth=(d[k] for k in ("context","history","owner","depth"))
    else:
        contexts,history,owner,depth=features(model,receipt)
        np.savez_compressed(cache,context=contexts,history=history,owner=owner,depth=depth)
    rng=np.random.default_rng([args.seed,31555])
    ids=rng.permutation(len(contexts));n_val=max(16,len(ids)//5)
    val_ids,train_ids=ids[:n_val],ids[n_val:]
    train_mask=np.isin(owner,train_ids);val_mask=~train_mask
    k=jax.random.PRNGKey(args.seed)
    enc=flow.TaskEncoder()
    dec=MLP(flow.TASK_SIZE,(64,64))
    params=dict(encoder=enc.init(jax.random.fold_in(k,1),jnp.zeros(flow.TASK_SIZE)),
                decoder=dec.init(jax.random.fold_in(k,2),jnp.zeros(flow.CODE_SIZE)))
    opt=optax.adam(3e-4)
    state=opt.init(params)
    @jax.jit
    def codec_step(p,s,x):
        def objective(p):
            z=enc.apply(p["encoder"],x)
            reconstruction=dec.apply(p["decoder"],z)
            return jnp.square(reconstruction-x).mean()
        loss,g=jax.value_and_grad(objective)(p)
        change,s=opt.update(g,s,p)
        return optax.apply_updates(p,change),s,loss
    best=None;best_codec=None
    for it in range(args.codec_updates):
        batch=contexts[rng.choice(train_ids,size=64,replace=True)]
        params,state,loss=codec_step(params,state,batch)
        if (it+1)%250==0 or it+1==args.codec_updates:
            recon=np.asarray(dec.apply(params["decoder"],enc.apply(params["encoder"],contexts[val_ids])))
            score=float(np.mean(np.square(recon-contexts[val_ids])))
            if best is None or score<best:
                best,best_codec=score,params
    params=best_codec
    codes=np.asarray(enc.apply(params["encoder"],contexts))
    code_mean=codes[train_ids].mean(0)
    code_std=np.maximum(codes[train_ids].std(0),.05)
    hmean=history[train_mask].mean(0)
    hstd=np.maximum(history[train_mask].std(0),.03)
    normalized=(history-hmean)/hstd
    targets=(codes[owner]-code_mean)/code_std
    network=flow.Velocity()
    weights=network.init(jax.random.fold_in(k,3),jnp.zeros(flow.CODE_SIZE),jnp.zeros(1),jnp.zeros(net.WIDTH))
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(3e-4))
    state=optimizer.init(weights)
    @jax.jit
    def update(p,s,h,z,key):
        value,g=jax.value_and_grad(flow.flow_loss)(p,h,z,key)
        changes,s=optimizer.update(g,s,p)
        return optax.apply_updates(p,changes),s,value
    test=np.flatnonzero(val_mask);train=np.flatnonzero(train_mask)
    starts=np.searchsorted(owner,np.arange(len(contexts)),side="left")
    counts=np.searchsorted(owner,np.arange(len(contexts)),side="right")-starts
    val_indices=rng.choice(test,size=min(2048,len(test)),replace=False)
    evaluate=jax.jit(flow.flow_loss)
    best_loss=float("inf");best_flow=None;trace=[]
    train_h,train_z=jax.device_put(normalized),jax.device_put(targets)
    for it in range(args.flow_updates):
        # Sample history depth approximately uniformly at the world level,
        # avoiding a preference for worlds with long unsuccessful roll-ins.
        # BOS receives one eighth of batches, preserving broad prior support.
        worlds=rng.choice(train_ids,size=512,replace=True)
        indices=starts[worlds]+(rng.random(len(worlds))*counts[worlds]).astype(int)
        if it%8==0:
            start_indices=train[depth[train]==0]
            indices=rng.choice(start_indices,size=512,replace=True)
        weights,state,loss=update(weights,state,train_h[indices],train_z[indices],jax.random.fold_in(k,10000+it))
        if (it+1)%500==0 or it+1==args.flow_updates:
            score=float(evaluate(weights,train_h[val_indices],train_z[val_indices],jax.random.fold_in(k,991)))
            row=dict(stage="flow_validation",updates=it+1,training_loss=float(loss),validation_loss=score)
            log(folder,row);trace.append(row)
            if score<best_loss: best_loss,best_flow=score,weights
    noise=jax.random.normal(jax.random.fold_in(k,77),(8,flow.CODE_SIZE))
    posterior=dict(encoder=model["params"]["encoder"],spectral=model["spectral"],norm=model["norm"],
                   history_mean=hmean,history_std=hstd,codec=params,code_mean=code_mean,code_std=code_std,
                   flow=best_flow,noise=noise)
    # Proper distribution scoring on held-out task contexts; no test layouts.
    predict=jax.jit(lambda h:flow.sample_normalized(best_flow,h,
                    jax.random.normal(jax.random.fold_in(k,78),(16,flow.CODE_SIZE)),16))
    part=np.asarray(predict(train_h[val_indices]))
    decoded=np.asarray(dec.apply(params["decoder"],part*code_std+code_mean))
    truth=contexts[owner[val_indices]]
    distance=np.linalg.norm(decoded-truth[:,None,:],axis=-1)
    pair=np.linalg.norm(decoded[:,:,None,:]-decoded[:,None,:,:],axis=-1)
    energy=distance.mean(1)-.5*pair.mean((1,2))
    diagnostics=dict(codec_validation_mse=best,flow_validation_loss=best_loss,posterior_energy_score=float(energy.mean()),
                     mean_context_mse=float(np.square(decoded.mean(1)-truth).mean()),
                     closest_of_16_context_l2=float(distance.min(1).mean()),
                     sample_pairwise_l2=float(pair.mean()),
                     training_worlds=len(train_ids),validation_worlds=len(val_ids),
                     training_histories=int(train_mask.sum()),validation_histories=int(val_mask.sum()),
                     prior_mean_mse=float(np.square(contexts[train_ids].mean(0)-truth).mean()))
    weight=folder/"posterior.msgpack"
    durable_bytes(weight,to_bytes(posterior))
    atomic(folder/"fit.json",dict(completed=True,posterior_sha256=sha(weight),config=config,
                                  validation=diagnostics,trace=trace,seconds=perf_counter()-begin))
    print(json.dumps(diagnostics),flush=True)

if __name__=="__main__":main()
