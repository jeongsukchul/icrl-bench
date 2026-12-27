"""Independent deterministic or stochastic evaluation of a frozen native Teacher."""
import argparse
from pathlib import Path
from time import perf_counter

import run_crax_native_latent_teacher as runner
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, restored, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stochastic",action="store_true")
    p.add_argument("--seed",type=int,default=runner.EVAL_SEED)
    p.add_argument("--worlds",type=int,default=100)
    p.add_argument("--batch",type=int,default=20)
    p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--cohorts",nargs="+",choices=("ID","OOD"),default=("ID","OOD"))
    p.add_argument("--swap",action="store_true")
    args=p.parse_args()
    if args.source.resolve()==args.output.resolve():p.error("Use a separate immutable evaluation output")
    if min(args.worlds,args.batch,args.episodes)<1:p.error("Invalid evaluation size")
    fit=runner.load(args.source/"fit.json")
    cfg=runner.load(args.source/"config.json")
    if not fit["completed"] or fit["policy_sha256"]!=sha(args.source/"policy.msgpack"):
        raise RuntimeError("Evaluation requires a verified Teacher")
    if cfg["model_sha256"]!=sha(Path(model.__file__)):
        raise RuntimeError("Evaluation model version differs")
    settings=model.Settings(**cfg["learning"]["settings"])
    params=restored(args.source/"policy.msgpack")
    args.output.mkdir(parents=True,exist_ok=True)
    collector=runner.Collector(args.episodes,cfg["learning"]["horizon"],settings,
                               public_reset=cfg["learning"]["public_reset"])
    scores={};started=perf_counter()
    try:
        for cohort in args.cohorts:
            s=runner.evaluate(collector,params,seed=args.seed,cohort=cohort,worlds=args.worlds,
                batch=args.batch,policy_hash=fit["policy_sha256"],stochastic=args.stochastic,
                output=args.output/f"{cohort.lower()}.json",stage_folder=args.output)
            scores[cohort]=dict(s,cost_per_step=s["cost"]/max(s["episode_length"],1.))
        if args.swap:
            s=runner.evaluate(collector,params,seed=args.seed,cohort="ID",worlds=args.worlds,batch=args.batch,
                policy_hash=fit["policy_sha256"],stochastic=args.stochastic,swap=True,
                output=args.output/"id_swapped.json",stage_folder=args.output)
            scores["ID_swapped"]=dict(s,cost_per_step=s["cost"]/max(s["episode_length"],1.))
        atomic(args.output/"result.json",dict(completed=True,source=str(args.source.resolve()),
            policy_sha256=fit["policy_sha256"],stochastic=args.stochastic,metrics=scores,seconds=perf_counter()-started))
    finally:collector.close()


if __name__=="__main__":
    main()
