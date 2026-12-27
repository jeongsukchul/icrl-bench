"""Plan, prepare or execute the paired DarkPoint posterior study."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from icrl_bench.artifacts import sha
from icrl_bench.pipelines.darkpoint_study import FIELDS, preparation, validate
from icrl_bench.tasks import DARKPOINT

DEFAULT = Path(__file__).resolve().parents[1] / "configs/studies/darkpoint/paired.yaml"


def prepare(args, methods, study, data):
    from crax_native_point import configure_paper_model

    from icrl_bench.context.native_latent_teacher import TaskSettings
    from icrl_bench.pipelines.crax_posterior import Protocol

    t, a, _, fit, split = data
    configure_paper_model()
    settings = TaskSettings(**t["settings"])
    protocol = Protocol(DARKPOINT.name, DARKPOINT.episodes, DARKPOINT.horizon)
    opts = SimpleNamespace(
        seed=fit["seed"],
        adapter_batch=fit["batch"],
        adapter_epochs=fit["epochs"],
        attention=fit["attention"],
        learner_attention="xla_block256",
        encoder_remat="on",
        nfe=args.nfe,
    )
    with np.load(args.source / "archive/data.npz", allow_pickle=False) as items:
        archive = {name: items[name] for name in ("frames", "evidence", "valid", "z")}
    if len(archive["z"]) != a["tasks"] or int(archive["valid"].sum()) != a["steps"]:
        raise ValueError("Archive cardinality mismatch")
    for method in sorted(methods - {"none", "fm"}):
        study.fit_adapter(
            opts, protocol, settings, archive, split, method, args.output, a, sample_cap=fit["sample_cap"]
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["plan", "prepare", "train", "report"])
    cli.add_argument("--config", type=Path, default=DEFAULT)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arm")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--allow-cpu", action="store_true")
    args = cli.parse_args()
    if args.stage == "report":
        from icrl_bench.evaluation.paired_darkpoint import report

        print(report(args.output))
        return
    if args.source is None:
        cli.error("--source is required for plan, prepare and train")
    cfg = yaml.safe_load(args.config.read_text())
    validate(cfg)
    if args.arm and args.arm not in cfg["arms"] or args.seed is not None and args.seed not in cfg["seeds"]:
        cli.error("Select an arm and seed declared in the study")
    for k in FIELDS:
        setattr(args, k, cfg[k])
    import jax
    import run_crax_multitask_posterior as study

    t, a, f, fit, split = data = preparation(args.source, study)
    prep = t["steps"] + t.get("validation_steps", 0) + a["steps"]
    arms = {k: v for k, v in cfg["arms"].items() if not args.arm or args.arm == k}
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    if args.total_steps <= prep:
        cli.error("Budget must exceed preparation cost")
    if args.stage == "plan":
        for name, arm in arms.items():
            cost = 0 if arm.get("full_budget") else prep
            print(name, arm, "seeds", seeds, "preparation", cost, "student", args.total_steps - cost)
        return
    if not args.allow_cpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        cli.error("Select one GPU with CUDA_VISIBLE_DEVICES")
    jax.config.update("jax_default_matmul_precision", "highest")
    root = args.output.resolve()
    if root == args.source.resolve() or args.source.resolve() in root.parents:
        cli.error("Use a separate output directory")
    study.config(
        root,
        dict(
            study=cfg,
            teacher=t["sha256"],
            archive=a["sha256"],
            fm=f["sha256"],
            split=sha(args.source / "archive/split.json"),
        ),
    )
    if args.stage == "prepare":
        prepare(args, {arm["estimator"] for arm in arms.values()}, study, data)
        return
    for method in {arm["estimator"] for arm in arms.values()} - {"none", "fm"}:
        if not study.complete(root / "models" / method, "model.msgpack"):
            cli.error(f"Run prepare first. Missing {method}")
    from run_crax_scared_latent_ablation import run

    for seed in seeds:
        for name, arm in arms.items():
            opts = SimpleNamespace(**vars(args))
            opts.output = root / f"seed_{seed}" / name
            opts.seed, opts.latent_input = seed, name
            run(opts, arm=arm, models=root / "models")


if __name__ == "__main__":
    main()
