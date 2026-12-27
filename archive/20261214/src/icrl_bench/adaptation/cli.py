"""Bank-free RMA adaptation stages, each using an explicitly supplied work directory."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax.serialization import to_bytes

from icrl_bench.artifacts import Artifacts, atomic, durable_bytes, restored, sha
from icrl_bench.pipelines.f1tenth_config import load_config
from icrl_bench.env.track import track_source


def initialize(root, student, config=None):
    student, root = Path(student), Path(root)
    if student.is_dir():
        recipe = json.loads((student / "recipe.json").read_text())
        student = student / "policy.msgpack"
    elif config:
        recipe = load_config(config)
    else:
        raise ValueError("A standalone policy file requires --config with the explicit policy metadata")
    teacher = recipe.get("teacher", {})
    if not teacher.get("bounded_context", True):
        raise ValueError("This controller uses the bounded encoder-image context support")
    saved = restored(student)
    params = saved.get("params", saved)
    if "teacher" not in params["policy"] or "adapter" not in params["policy"]:
        raise ValueError("An RMA Student policy with frozen Teacher and MLP adapter is required")
    motor = params["policy"]["teacher"]["params"]["motor"]
    if set(k for k in motor if k.startswith("Dense_")) != {f"Dense_{i}" for i in range(4)}:
        raise ValueError("The current observed critic protocol expects a three-hidden-layer motor")
    if "noise_scale" not in teacher:
        raise ValueError(
            "Set teacher.noise_scale explicitly; a checkpoint does not encode stochastic motor scale"
        )
    params = dict(params, motor_noise_scale=jnp.asarray(float(teacher["noise_scale"])))
    root.mkdir(parents=True, exist_ok=False)
    (root / "data").mkdir()
    (root / "reports").mkdir()
    atomic(root / "recipe.json", recipe)
    durable_bytes(root / "data/frozen_params.msgpack", to_bytes(params))
    atomic(
        root / "manifest.json",
        dict(
            schema_version=1,
            source_policy_sha256=sha(student),
            frozen_policy_sha256=sha(root / "data/frozen_params.msgpack"),
            motor_noise_scale=float(params["motor_noise_scale"]),
            inference_bank=False,
            track=track_source(recipe["environment"]["map"]),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--cpu", action="store_true", help="CPU fixture; not a reported experiment")
    stages = parser.add_subparsers(dest="stage", required=True)
    init = stages.add_parser("init")
    init.add_argument("--student", required=True)
    init.add_argument("--config")
    collect = stages.add_parser("collect")
    collect.add_argument("--cohort", choices=["ID", "OOD"], required=True)
    collect.add_argument("--seed", type=int, required=True)
    dataset = stages.add_parser("dataset")
    dataset.add_argument("--seeds", type=int, nargs="+")
    critic = stages.add_parser("critic")
    critic.add_argument("--updates", type=int, default=16384)
    flow = stages.add_parser("flow")
    flow.add_argument("--updates", type=int, default=32768)
    flow.add_argument("--initialize")
    am = stages.add_parser("am")
    am.add_argument("--config", required=True)
    am.add_argument("--resume")
    evaluate = stages.add_parser("evaluate")
    evaluate.add_argument("--config", required=True)
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    store = Artifacts(args.workdir, fixture=args.cpu)
    if args.stage == "init":
        initialize(store.root, args.student, args.config)
    elif args.stage == "collect":
        from icrl_bench.adaptation.collect import collect

        collect(store, args.cohort, args.seed, cpu=args.cpu)
    elif args.stage == "dataset":
        from icrl_bench.adaptation.dataset import build

        print(json.dumps(build(store, seeds=args.seeds), indent=2))
    elif args.stage == "critic":
        from icrl_bench.adaptation.fit_critic import fit

        fit(store, args.updates, cpu=args.cpu)
    elif args.stage == "flow":
        from icrl_bench.adaptation.fit_flow import fit

        fit(store, args.updates, cpu=args.cpu, initialize=args.initialize)
    elif args.stage == "am":
        from icrl_bench.adaptation.fit_am import fit

        fit(store, load_config(args.config), cpu=args.cpu, resume=args.resume)
    elif args.stage == "evaluate":
        from icrl_bench.adaptation.evaluate import drive

        drive(store, load_config(args.config), cpu=args.cpu)


if __name__ == "__main__":
    main()
