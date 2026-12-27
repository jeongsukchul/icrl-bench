"""Audit whether the actual Teacher code predicts contact evidence."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

from run_crax_native_direct_z import load_teacher,read_archive,split_tasks
from eval_native_direct_z_coverage import GRID,POINTS,indices
from icrl_bench.inference.evidence import native_interaction_evidence as model
from icrl_bench.artifacts import atomic,durable_bytes,sha


def cells(data,ids):
    task=[];xy=[];target=[];count=[]
    for i in ids:
        x=data["x"][i]
        mask=data["valid"][i] & (np.arange(len(x))>0) & (np.abs(x[:,12:14])<=1.).all(1)
        idx=indices(x[mask,12:14])
        n=np.bincount(idx,minlength=len(POINTS))
        c=np.bincount(idx,weights=(x[mask,29]>0).astype(float),minlength=len(POINTS))
        used=np.flatnonzero(n)
        task.extend([i]*len(used));xy.extend(POINTS[used]);target.extend(c[used]/n[used]);count.extend(n[used])
    return dict(task=np.asarray(task,np.int32),xy=np.asarray(xy,np.float32),
                y=np.asarray(target,np.float32),n=np.asarray(count,np.float32))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True);p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True);p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch",type=int,default=512)
    args=p.parse_args();args.run_dir.mkdir(parents=True,exist_ok=True)
    jax.config.update("jax_default_matmul_precision","highest")
    tp,settings,digest=load_teacher(args.teacher)
    data,receipt=read_archive([args.archive],tp,settings)
    split=split_tasks(data,8,20265003)
    D=settings.code_size
    mu=data["z"][split["train"]].mean(0);std=np.maximum(data["z"][split["train"]].std(0),.05)
    z=(data["z"]-mu)/std
    datasets={k:cells(data,v) for k,v in split.items()}
    reports={}
    for conditioned in (True,False):
        net=model.ContactLikelihood(conditioned)
        params=net.init(jax.random.PRNGKey(410),jnp.zeros((1,D)),jnp.zeros((1,2)))
        opt=optax.adamw(.001,weight_decay=1e-5);state=opt.init(params)
        @jax.jit
        def update(p,s,z,x,y,n):
            def loss(p):
                w=jnp.sqrt(n)
                return jnp.sum(w*model.nll(net.apply(p,z,x),y))/jnp.maximum(w.sum(),1.)
            l,g=jax.value_and_grad(loss)(p)
            delta,s=opt.update(g,s,p)
            return optax.apply_updates(p,delta),s,l
        @jax.jit
        def prediction(p,z,x):
            return jax.nn.sigmoid(net.apply(p,z,x))
        def evaluate(p,d,swap=False):
            task=d["task"];codes=z[task]
            if swap:
                shuffled=np.roll(np.unique(task),1)
                mapping=dict(zip(np.unique(task),shuffled,strict=True))
                codes=z[np.asarray([mapping[i] for i in task])]
            pr=np.asarray(prediction(p,codes,d["xy"]))
            loss=-(d["y"]*np.log(np.clip(pr,1e-6,1.))+(1-d["y"])*np.log(np.clip(1-pr,1e-6,1.)))
            brier=np.square(pr-d["y"])
            def task_mean(x):
                s=np.bincount(task,weights=x*d["n"]);n=np.bincount(task,weights=d["n"])
                return float((s[n>0]/n[n>0]).mean())
            return dict(logloss=task_mean(loss),brier=task_mean(brier),cells=len(task),tasks=len(np.unique(task)),
                        actual_prevalence=float(np.average(d["y"],weights=d["n"])),
                        predicted_prevalence=float(np.average(pr,weights=d["n"])))
        train=datasets["train"];best=float("inf");best_params=params;curve=[];tic=perf_counter()
        for ep in range(args.epochs):
            order=np.random.default_rng([42,ep]).permutation(len(train["task"]))
            losses=[]
            for start in range(0,len(order),args.batch):
                ix=order[start:start+args.batch]
                extra=args.batch-len(ix)
                mask=np.arange(args.batch)<len(ix)
                ix=np.pad(ix,(0,extra),mode="edge")
                params,state,l=update(params,state,z[train["task"][ix]],train["xy"][ix],train["y"][ix],
                                     np.where(mask,train["n"][ix],0))
                losses.append(float(l))
            val=evaluate(params,datasets["validation"])
            if val["logloss"]<best:best=val["logloss"];best_params=params;best_epoch=ep+1
            curve.append(dict(epoch=ep+1,train=float(np.mean(losses)),validation=val))
        name="conditioned" if conditioned else "position_only"
        path=args.run_dir/f"{name}.msgpack"
        durable_bytes(path,to_bytes(dict(params=best_params,z_mean=mu,z_std=std)))
        reports[name]=dict(best_epoch=best_epoch,validation_logloss=best,
                          test=evaluate(best_params,datasets["test"]),
                          swapped_code_test=evaluate(best_params,datasets["test"],True),
                          seconds=perf_counter()-tic,checkpoint=path.name,checkpoint_sha256=sha(path),curve=curve)
        print(name,{k:v for k,v in reports[name].items() if k!="curve"},flush=True)
    atomic(args.run_dir/"result.json",dict(teacher_sha256=digest,source="actual logged previous-cost events on public post-positions",
        grid=GRID,train_maps=len(split["train"]),validation_maps=len(split["validation"]),test_maps=len(split["test"]),
        archive_sha256=[x["sha256"] for x in receipt],models=reports))


if __name__=="__main__":main()
