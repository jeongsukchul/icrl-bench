"""Version11 bank-free FM/AM runtime; observable history is the only policy condition."""

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore

from icrl_bench.adaptation.controller import HypothesisController
from icrl_bench.deployment.rma_student_core import RMAStudentController, finite


class FlowController(RMAStudentController):
    def __init__(self, model, flow_parameters, root_key):
        self.model, self.flow_parameters = model, flow_parameters
        key = np.asarray(root_key)
        if key.shape != (2,) or key.dtype != np.uint32:
            raise ValueError("Expected an explicit uint32[2] root key")
        self.root_key = jnp.asarray(key)
        super().__init__(None)

    def reset(self):
        super().reset()
        self.steps, self.last_plan = 0, None

    def propose(self, base_observation):
        if self.pending is not None:
            raise ValueError("Record or cancel the previous action first")
        observation = finite(base_observation, (96,))
        current = np.concatenate([observation, self.previous_action])
        key = jax.random.fold_in(self.root_key, self.steps)
        plan = jax.device_get(
            self.model.plan(
                self.flow_parameters, jnp.asarray(self.history)[None], jnp.asarray(current)[None], key[None]
            )
        )
        plan = jax.tree_util.tree_map(lambda value: value[0], plan)
        if not bool(plan["valid"]):
            raise ValueError("Invalid hypothesis/critic evaluation")
        action = finite(plan["action"], (2,))
        self.pending = (observation[:16].copy(), action.copy())
        self.last_plan = plan
        return action.copy()

    def record_action(self, action=None):
        super().record_action(action)
        self.steps += 1


def load_bundle(directory, root_key=None):
    directory = Path(directory).resolve()
    contract = json.loads((directory / "contract.json").read_text())
    if (contract.get("contract_version"), contract.get("observation_variant")) != (
        11,
        "rma_continuous_hypothesis_v1",
    ):
        raise ValueError("Wrong continuous FM/AM bundle contract")
    if contract.get("inference_bank_used") is not False:
        raise ValueError("A continuous bundle must not contain an inference bank")
    for name, digest in contract["sha256"].items():
        path = (directory / name).resolve()
        if directory not in path.parents or path.is_symlink():
            raise ValueError("Invalid bundle member")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Bundle checksum mismatch: " + name)
    package = Path(__file__).resolve().parents[1]
    for name in contract["runtime_modules"]:
        local = package / name.split("/", 1)[1]
        if hashlib.sha256(local.read_bytes()).hexdigest() != contract["sha256"][name]:
            raise RuntimeError("Installed runtime differs; execute the bundled runtime")
    raw = msgpack_restore((directory / "controller.msgpack").read_bytes())
    if not all(np.isfinite(value).all() for value in jax.tree_util.tree_leaves(raw)):
        raise ValueError("Non-finite controller parameters")
    payload = jax.tree_util.tree_map(jnp.asarray, raw)
    model = HypothesisController.from_parameters(
        payload["student"], payload["heads"], payload["mean"], payload["scale"], **contract["selector"]
    )
    base = json.loads((directory / "base_contract.json").read_text())
    if base["actor_observation_size"] != 96 or base["deployment_obs_delay_steps"] != 0:
        raise ValueError("Expected clean96D observations")
    controller = FlowController(
        model, payload["flow"], np.asarray([0, 0], np.uint32) if root_key is None else root_key
    )
    return controller, contract, base
