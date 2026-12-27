"""DarkPoint controlled ambiguity study. Training uses the frozen Teacher as target only."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from flax.serialization import to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, restored, sha
from icrl_bench.context.estimators.controlled import train
from icrl_bench.context.native_latent_teacher import TaskSettings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "diagnose", "rollout", "report"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/studies/darkpoint/multimodality.yaml"))
    parser.add_argument("--seed", type=int, help="Run one configured estimator seed")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seed is not None and (args.seed not in cfg["seeds"] or args.stage == "report"):
        parser.error("--seed requires a configured seed and a non-report stage")
    path = args.source / "teacher/policy.msgpack"
    fit = json.loads((path.parent / "fit.json").read_text())
    if not fit["completed"] or sha(path) != fit["sha256"]:
        raise ValueError("Teacher hash mismatch")
    ref = restored(path)
    settings = TaskSettings(**fit["settings"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    recipe = dict(cfg=cfg, teacher_sha256=fit["sha256"])
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != recipe:
        raise ValueError("Do not mix studies")
    if not (out / "config.json").exists():
        atomic(out / "config.json", recipe)
    if args.stage == "report":
        from icrl_bench.evaluation.controlled import report

        return report(out, cfg)
    for seed in cfg["seeds"] if args.seed is None else [args.seed]:
        dest = out / str(seed)
        dest.mkdir(exist_ok=True)
        checkpoint = dest / "heads.msgpack"
        if args.stage == "fit":
            model, loss = train(cfg, ref, settings, seed)
            durable_bytes(checkpoint, to_bytes(model))
            np.savetxt(dest / "loss.csv", loss, delimiter=",", header="point,gaussian,fm")
            atomic(
                dest / "fit.json",
                dict(sha256=sha(checkpoint), updates=len(loss), last100=loss[-100:].mean(0).tolist()),
            )
            print(seed, loss[-100:].mean(0), flush=True)
        else:
            if sha(checkpoint) != json.loads((dest / "fit.json").read_text())["sha256"]:
                raise ValueError("Estimator hash mismatch")
            model = restored(checkpoint)
            if args.stage == "diagnose":
                from icrl_bench.evaluation.controlled import diagnose

                diagnose(cfg, ref, settings, model, dest)
            else:
                from icrl_bench.pipelines.controlled import rollout

                rollout(cfg, ref, settings, model, dest)


if __name__ == "__main__":
    main()
