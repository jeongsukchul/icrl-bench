"""Export only current continuous FM/AM inference artifacts and a pinned small runtime."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes

from icrl_bench.adaptation.controller import HypothesisController, load_posterior
from icrl_bench.artifacts import sha
from icrl_bench.deployment.bootstrap import load_pinned_flow_bundle
from icrl_bench.deployment.export_rma import base_contract
from icrl_bench.deployment.licenses import copy_licenses

RUNTIME = [
    "__init__.py",
    "rl/__init__.py",
    "rl/networks.py",
    "rma/__init__.py",
    "rma/adapter.py",
    "rma/context.py",
    "rma/models.py",
    "rma/response.py",
    "adaptation/__init__.py",
    "adaptation/controller.py",
    "adaptation/functional.py",
    "adaptation/critic.py",
    "flow/__init__.py",
    "flow/adjoint.py",
    "flow/integrators.py",
    "flow/boltzmann.py",
    "flow/robust.py",
    "deployment/__init__.py",
    "deployment/rma_student_core.py",
    "deployment/flow_bundle.py",
    "deployment/racecar_policy_core.py",
]


def export_flow_bundle(
    store,
    wrapper,
    output,
    *,
    source="posterior_reference",
    reduction="mean",
    selection="h75_high",
    candidates=5,
):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if store.manifest().get("track") != wrapper.track_source:
        raise ValueError("Export track differs from the adaptation inputs")
    model = HypothesisController(store, reduction, selection, candidates=candidates)
    reference = load_posterior(store)
    if source == "posterior_reference":
        flow = reference
    else:
        flow, receipt = store.checked_model(source)
        if receipt.get("reference_sha256") != sha(store.root / "runs/posterior_reference/best.msgpack"):
            raise ValueError("AM reference changed")
        if receipt.get("ensemble_sha256") != sha(store.root / "runs/cost_observed_ensemble8/best.msgpack"):
            raise ValueError("AM ensemble changed")
    payload = dict(
        student=model.risk.params, heads=model.objective.heads, flow=flow, mean=model.mean, scale=model.scale
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flow-export-", dir=output.parent) as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        copy_licenses(staged)
        (staged / "controller.msgpack").write_bytes(to_bytes(payload))
        base = base_contract(wrapper)
        (staged / "base_contract.json").write_text(json.dumps(base, indent=2))
        env, reference = wrapper.env, wrapper.env.speed_reference
        arrays = {
            name: np.asarray(getattr(env.track, name), np.float32)
            for name in ["xs", "ys", "ss", "yaws", "curvatures", "widths"]
        }
        np.savez(
            staged / "track.npz",
            **arrays,
            length=np.asarray(reference.length),
            reference_ss=np.asarray(reference.ss),
            reference_speed_squared=np.asarray(reference.speed_squared),
        )
        package = Path(__file__).resolve().parents[1]
        fingerprint = hashlib.sha256(b"".join((package / name).read_bytes() for name in RUNTIME)).hexdigest()[
            :12
        ]
        namespace = "safe_racing_runtime_" + fingerprint
        for name in RUNTIME:
            target = staged / namespace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            content = (package / name).read_text().replace("from icrl_bench.", "from " + namespace + ".")
            content = content.replace("import icrl_bench.", "import " + namespace + ".")
            target.write_text(content)
        shutil.copyfile(Path(__file__).with_name("bootstrap.py"), staged / "load_bundle.py")
        contract = dict(
            contract_version=11,
            observation_variant="rma_continuous_hypothesis_v1",
            inference_bank_used=False,
            training_data_included=False,
            policy_hz=base["policy_hz"],
            action_params=base["action_params"],
            action_order=base["action_order"],
            selector=dict(
                reduction=reduction,
                selection=selection,
                candidates=candidates,
                options=store.recipe().get("flow", {}),
            ),
            source=source,
            source_policy_sha256=sha(store.root / "data/frozen_params.msgpack"),
            track_source=wrapper.track_source,
            runtime_package=namespace,
            runtime_modules=[namespace + "/" + name for name in RUNTIME],
            training_lineage={
                name: sha(store.root / name)
                for name in [
                    "data/frozen_params.msgpack",
                    "data/posterior_normalization.npz",
                    "runs/cost_observed_ensemble8/best.msgpack",
                    "runs/cost_observed_ensemble8/result.json",
                    "runs/posterior_reference/best.msgpack",
                    "runs/posterior_reference/result.json",
                    "runs/" + source + "/best.msgpack",
                    "runs/" + source + "/result.json",
                ]
            },
            sha256={str(p.relative_to(staged)): sha(p) for p in staged.rglob("*") if p.is_file()},
        )
        (staged / "contract.json").write_text(json.dumps(contract, indent=2))
        key = jax.random.PRNGKey(17)
        restored, _, _ = load_pinned_flow_bundle(staged, root_key=key)
        observation = np.random.default_rng(0).uniform(-1, 1, 96).astype(np.float32)
        actual = restored.propose(observation)
        expected = model.plan(
            flow,
            jnp.zeros((1, 50, 18)),
            jnp.asarray(np.concatenate([observation, np.zeros(2, np.float32)]))[None],
            jax.random.fold_in(key, 0)[None],
        )["action"][0]
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=1e-5)
        (staged / "README.txt").write_text(
            "Continuous FM/AM RMA controller. No finite context bank or training dataset.\n"
            "From this directory: from load_bundle import load_pinned_flow_bundle; load_pinned_flow_bundle('.')\n"
            "Build96 observations with the base contract; propose(obs96), then record_action(actual_normalized_action).\n"
        )
        for cache in staged.rglob("__pycache__"):
            shutil.rmtree(cache)
        staged.rename(output)
    return contract
