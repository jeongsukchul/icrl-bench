"""Collect common on-policy training tasks for frozen-code adapter refinement.

Actual executed blind histories are labeled with original static c only for
training. No privileged input is supplied to the action/sampling function.
Each committed chunk is a complete collection of K20 trials.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import to_bytes
import jax
import numpy as np

from crax_native_point import configure_paper_model
from run_crax_native_direct_z import Collector,load_teacher,key,score
from icrl_bench.context.estimators import native_direct_z as adapter
from icrl_bench.artifacts import atomic,log,restored,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--method",choices=("nominal","fm"),required=True)
    p.add_argument("--refresh",choices=("step","episode","episode_noise"),default="step")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--worlds",type=int,default=128)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--nfe",type=int,default=16)
    args=p.parse_args()
    if args.worlds<1 or args.batch<1 or args.worlds%args.batch:
        p.error("Use complete equally sized native batches")
    jax.config.update("jax_default_matmul_precision","highest")
    configure_paper_model()
    params,settings,digest=load_teacher(args.teacher)
    fit=json.loads((args.model_dir/"fit.json").read_text())
    if (fit["teacher_sha256"]!=digest or sha(args.model_dir/"adapter.msgpack")!=fit["adapter_sha256"]
        or fit["method"]!=args.method):
        raise RuntimeError("Roll-in model provenance changed")
    config=dict(teacher_sha256=digest,adapter_sha256=fit["adapter_sha256"],
                method=args.method,evidence_memory=fit.get("evidence_memory",False),
                refresh=args.refresh,worlds=args.worlds,batch=args.batch,seed=args.seed,nfe=args.nfe,
                episodes=adapter.EPISODES,horizon=adapter.HORIZON,cohort="train",privileged_actor=False)
    folder=args.run_dir
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text())!=config:
        raise RuntimeError("Roll-in configuration differs")
    atomic(folder/"config.json",config)
    model=restored(args.model_dir/"adapter.msgpack")
    collector=Collector(args.method,args.nfe,settings,args.refresh,True,fit.get("evidence_memory",False))
    rows=[]
    try:
        for round_i in range(args.worlds//args.batch):
            path=folder/f"belief-data-{round_i+1:03}.npz"
            receipt=path.with_suffix(".json")
            if receipt.exists():
                row=json.loads(receipt.read_text())
                if sha(path)!=row["sha256"]:
                    raise RuntimeError("Corrupt committed roll-in archive")
                rows.append(row)
                continue
            started=perf_counter()
            scenarios=collector.task.native_scenarios(np.random.default_rng([args.seed,round_i]),args.batch,"train")
            r,c,length,scene,clip,archive=collector.collect(model,params,scenarios,key(args.seed,51,round_i),record=True)
            adapter.archive_frames(archive["token"],archive["valid"],archive["budgets"])
            temp=path.with_suffix(".pending.npz")
            np.savez_compressed(temp,**archive)
            temp.replace(path)
            m=score(r,c,length,scenarios[1])
            row=dict(round=round_i+1,file=path.name,sha256=sha(path),worlds=args.batch,steps=int(length.sum()),
                     seconds=perf_counter()-started,**{k:m[k] for k in ("trial_return","cost","violation","safe_success_rate")})
            rows.append(row)
            atomic(receipt,row)
            log(folder,dict(stage="rollin",**row,total_steps=sum(v["steps"] for v in rows)))
        atomic(folder/"result.json",dict(completed=True,config=config,rounds=rows,
               total_steps=sum(v["steps"] for v in rows),total_worlds=sum(v["worlds"] for v in rows),
               collect_seconds=sum(v["seconds"] for v in rows)))
    finally:
        collector.close()


if __name__=="__main__":
    main()
