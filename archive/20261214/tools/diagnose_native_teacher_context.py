"""Check learned task-code dependence and geometry before fitting any Student."""
import argparse
from pathlib import Path

import jax
import numpy as np

import run_crax_native_latent_teacher as runner
from crax_native_point import NativeDarkPoint, exchange
from crax_scared_tasks import scenario_fingerprint
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, restored, sha


def contexts(task, cohort, worlds, batch):
    alpha,budget,seeds=task.evaluation_scenarios(runner.EVAL_SEED,worlds,cohort)
    rows=[];realized=[]
    for start in range(0,worlds,batch):
        sl=slice(start,start+batch);n=len(budget[sl]);lanes=np.arange(n);workers=task.pool(n)
        response=exchange(workers,lanes,"reset",[(float(a[0]),75,1,int(s),float(b),False)
                 for a,b,s in zip(alpha[sl],budget[sl],seeds[sl],strict=True)])
        realized.append(np.asarray([x[1] for x in response],np.float64))
        rows.append(np.asarray([x[1] for x in exchange(workers,lanes,"belief_state",[None]*n)],np.float32))
    return np.concatenate(rows),scenario_fingerprint(np.concatenate(realized),budget,seeds)


def statistics(z):
    z=np.asarray(z,np.float64)
    std=z.std(0);sv=np.linalg.svd(z-z.mean(0),compute_uv=False);p=sv**2
    p=p/max(p.sum(),1e-12)
    effective=float(np.exp(-np.sum(p*np.log(np.maximum(p,1e-30)))))
    rng=np.random.default_rng(20261203)
    ij=rng.integers(len(z),size=(4096,2))
    distances=np.linalg.norm(z[ij[:,0]]-z[ij[:,1]],axis=-1)
    return dict(dimension=z.shape[-1],samples=len(z),std=std.tolist(),active_dimensions=int((std>1e-3).sum()),
                effective_rank=effective,singular_values=sv.tolist(),saturation=float((np.abs(z)>.95).mean()),
                pair_distance_quantiles=np.percentile(distances,[10,50,90]).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--worlds",type=int,default=100)
    p.add_argument("--batch",type=int,default=20);args=p.parse_args()
    fit=runner.load(args.source/"fit.json");cfg=runner.load(args.source/"config.json")
    digest=fit["policy_sha256"]
    if sha(args.source/"policy.msgpack")!=digest:raise RuntimeError("Teacher policy hash mismatch")
    settings=model.Settings(**cfg["learning"]["settings"])
    if settings.context_mode!="latent":raise ValueError("Expected a learned task encoder")
    params=restored(args.source/"policy.msgpack")
    args.output.mkdir(parents=True,exist_ok=True)
    collector=runner.Collector(20,75,settings,public_reset=cfg["learning"]["public_reset"])
    try:
        swapped=runner.evaluate(collector,params,seed=runner.EVAL_SEED,cohort="ID",worlds=args.worlds,
            batch=args.batch,policy_hash=digest,swap=True,output=args.output/"id_swapped.json",
            stage_folder=args.output)
    finally:collector.close()
    manifest=runner.load(args.dataset/"manifest.json");dcfg=runner.load(args.dataset/"config.json")
    train=[]
    for row in manifest["chunks"]:
        f=args.dataset/row["file"]
        if sha(f)!=row["sha256"]:raise RuntimeError("Probe source dataset hash mismatch")
        with np.load(f,allow_pickle=False) as x:
            n=min(len(x["task_context"]),max(0,dcfg["tasks"]-dcfg["validation_tasks"]-row["first_task"]))
            if n:train.append(x["task_context"][:n])
    c_train=np.concatenate(train)
    enc=jax.jit(lambda c:model.encode_context(params,c,settings))
    z_train=np.asarray(enc(c_train))
    # Linear diagnostic only; no changes to the encoder or actor.
    Z=np.column_stack((z_train,np.ones(len(z_train))))
    reg=np.eye(Z.shape[1])*1e-3;reg[-1,-1]=0.
    coef=np.linalg.solve(Z.T@Z+reg,Z.T@c_train)
    task=NativeDarkPoint(1,75)
    result=dict(policy_sha256=digest,split="probe fit on fresh training layouts; eval unseen ID/OOD",
                train_statistics=statistics(z_train),metrics={},
                swapped_ID=runner.select_metrics(swapped))
    try:
        for cohort in ("ID","OOD"):
            c,fingerprint=contexts(task,cohort,args.worlds,args.batch)
            z=np.asarray(enc(c));pred=np.column_stack((z,np.ones(len(z))))@coef
            err=(pred-c)**2
            score=statistics(z)
            score.update(scenario_sha256=fingerprint,linear_probe_rmse=float(np.sqrt(err.mean())),
                         goal_xy_rmse=float(np.sqrt(err[:,:2].mean())),
                         hazard_xy_rmse=float(np.sqrt(err[:,2:18].mean())),
                         vase_xy_rmse=float(np.sqrt(err[:,18:].mean())))
            result["metrics"][cohort]=score
            np.savez_compressed(args.output/f"{cohort.lower()}_codes.npz",context=c,z=z)
    finally:task.close()
    atomic(args.output/"latent_statistics.json",result)


if __name__=="__main__":
    main()
