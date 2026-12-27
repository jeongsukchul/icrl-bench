"""Export a saved native actor or RMA Student without historical experiment factories."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np

from icrl_bench.artifacts import restored, sha
from icrl_bench.deployment.export_deploy import export_deployment_bundle
from icrl_bench.deployment.export_rma import export_rma_bundle
from icrl_bench.deployment.licenses import copy_licenses
from icrl_bench.env.factory import make_env
from icrl_bench.pipelines.f1tenth import create_trainer
from icrl_bench.pipelines.f1tenth_config import merge, trainer_config
from icrl_bench.rl.networks import SamplerPPONetworkParams


def profile_bundle(trainer, params, output):
    """The ROS observation contract includes both map-speed reference features."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle"
        contract = export_deployment_bundle(trainer, SimpleNamespace(params=params), staged)
        copy_licenses(staged)
        reference = trainer.env.env.speed_reference
        with np.load(staged / "track.npz") as saved:
            track = {k: saved[k] for k in saved.files}
        np.savez(
            staged / "track.npz",
            **track,
            reference_ss=np.asarray(reference.ss),
            reference_speed_squared=np.asarray(reference.speed_squared),
        )
        contract.update(
            contract_version=2,
            observation_variant="map_speed_reference_v1",
            reference_preview_distance=reference.preview_distance,
            reference_speed_cap=reference.speed_cap,
            reference_interpolation="periodic_linear_v_squared",
        )
        contract["features"] += ["map_target_speed", "preview_target_speed"]
        contract["norm_lows"] += [0.0, 0.0]
        contract["norm_highs"] += [float(trainer.env.env.params.v_max)] * 2
        contract["sha256"]["track.npz"] = sha(staged / "track.npz")
        (staged / "contract.json").write_text(json.dumps(contract, indent=2))
        staged.rename(output)
    return contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="PPO or RMA Student run")
    source.add_argument("--workdir", type=Path, help="Continuous FM/AM adaptation work directory")
    parser.add_argument("--source", default="posterior_reference", help="FM reference or learned AM run name")
    parser.add_argument("--reduction", choices=["min", "mean"], default="mean")
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--selection", choices=["random", "h75_high", "action_h75_low"], default="h75_high")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--format", choices=["bundle", "onnx"], default="bundle")
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.workdir:
        if args.format != "bundle":
            raise ValueError("The FM/AM controller exports a complete bundle; ONNX exports the PPO/RMA actor")
        from icrl_bench.artifacts import Artifacts
        from icrl_bench.deployment.export_flow import export_flow_bundle

        store = Artifacts(args.workdir)
        recipe = store.recipe()
        env = make_env(
            recipe, trainer_config(recipe), num_envs=1, seed=recipe.get("seed", 0), auto_reset=False
        )
        export_flow_bundle(
            store,
            env,
            args.output,
            source=args.source,
            reduction=args.reduction,
            selection=args.selection,
            candidates=args.candidates,
        )
        return
    recipe = json.loads((args.run / "recipe.json").read_text())
    path = args.run / "policy.msgpack"
    saved = restored(path)["params"]
    is_student = "adapter" in saved["policy"] and "teacher" in saved["policy"]
    if recipe.get("algorithm") == "teacher" and not is_student:
        raise ValueError("A privileged Teacher requires true domain factors; export a Student")
    if is_student:
        if recipe.get("teacher", {}).get("simnorm_dim") is not None:
            raise ValueError("This Student's SimNorm activation requires a simplex-aware exporter")
        if args.format == "onnx":
            from icrl_bench.deployment.export_onnx import export_student_to_onnx

            export_student_to_onnx(saved["policy"], args.output)
        else:
            config = trainer_config(recipe)
            env = make_env(recipe, config, num_envs=1, seed=recipe.get("seed", 0), auto_reset=False)
            export_rma_bundle(
                path,
                env,
                args.output,
                noise_scale=recipe.get("teacher", {}).get("noise_scale", 1.0),
                provenance=dict(policy_sha256=sha(path), recipe_sha256=sha(args.run / "recipe.json")),
            )
    else:
        export_recipe = merge(recipe, {"ppo": {"sampler": "uniform", "gmmvi_stabilization": False}})
        trainer, _ = create_trainer(export_recipe, num_envs=1)
        params = SamplerPPONetworkParams(**saved)
        if args.format == "onnx":
            from icrl_bench.deployment.export_onnx import export_policy_to_onnx

            export_policy_to_onnx(
                params, trainer.networks, str(args.output), observation_size=trainer.env.observation_size
            )
        else:
            profile_bundle(trainer, params, args.output)


if __name__ == "__main__":
    main()
