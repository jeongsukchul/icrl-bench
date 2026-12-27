"""One ROS-facing interface for current bundles and verified older bank bundles."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from icrl_bench.deployment.racecar_policy_core import NumpyPolicy, load_config


def _legacy_module(directory, name):
    # Old bundle templates contain pinned math and may depend on their own __file__.
    module_name = "_racecar_bundle_" + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, directory / name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class RuntimePolicy:
    obs_dim = 96

    def __init__(self, controller):
        self.controller = controller

    def predict(self, observation):
        return self.controller.propose(observation)

    def record_action(self, action):
        self.controller.record_action(action)

    def reset(self):
        self.controller.reset()


def load_runtime(directory, *, seed=0):
    directory = Path(directory).resolve()
    contract = json.loads((directory / "contract.json").read_text())
    version = contract.get("contract_version")
    for name, digest in contract["sha256"].items():
        member = Path(name)
        path = directory / member
        # Older research exports may reference a relocated report through a
        # symlink. Preserve that compatibility; the new v11 bundle is self-contained.
        if (
            member.is_absolute()
            or ".." in member.parts
            or version == 11
            and directory not in path.resolve().parents
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Invalid or changed bundle member: " + name)
    if version in {1, 2}:
        base = load_config(directory / "contract.json")
        return NumpyPolicy(directory / "actor.npz", base["actor_observation_size"]), base
    if version == 3:
        from icrl_bench.deployment.rma_student_core import RMAStudentController, load_bundle

        actor, _, base = load_bundle(directory)
        return RuntimePolicy(RMAStudentController(actor)), base
    import jax

    jax.config.update("jax_default_matmul_precision", "highest")

    key = np.asarray(jax.random.PRNGKey(seed))
    if version == 11:
        from icrl_bench.deployment.bootstrap import load_pinned_flow_bundle

        controller, _, base = load_pinned_flow_bundle(directory, key)
        return RuntimePolicy(controller), base
    if version in {4, 5, 6, 7, 8, 9, 10}:
        name = (
            "rma_context_core.py"
            if version == 4
            else "rma_laser_core.py"
            if version < 8
            else "rma_family_core.py"
        )
        if name not in contract["sha256"]:
            raise ValueError("The legacy runtime must be pinned in the bundle manifest")
        module = _legacy_module(directory, name)
        model, _, base = module.load_bundle(directory)
        controller = module.ContextController if version == 4 else module.LASERController
        return RuntimePolicy(controller(model, key)), base
    raise ValueError("Unsupported deployment contract version")
