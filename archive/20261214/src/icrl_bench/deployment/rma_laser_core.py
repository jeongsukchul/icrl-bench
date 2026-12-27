"""Complete LASER/H75 inference template, materialized by the offline exporter.

The exporter inserts the exact audited proposal/scoring/selection methods.
Runtime inputs are causal observations; physical truth is never an input.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import msgpack_restore

# A verified bundle supplies its pinned implementations in load_bundle().
TeacherPolicy = VectorField = AdjointConfig = None


def _finite(value, shape):
    value = np.asarray(value, np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Expected finite input " + str(shape))
    return value


class LASERCatalog:
    def __init__(self, policy, teacher, theta, belief):
        self.policy = policy
        self.teacher = teacher
        self.theta = theta
        self.encoded = teacher.apply(policy["teacher"], theta, method=teacher.encode)
        self.low = theta[:, 5] <= -0.5
        self.precision = belief["likelihood_precision"]
        self.prediction = jnp.stack(
            [
                (self.encoded - belief[f"group{g}_mean_context"]) @ belief[f"group{g}_coefficient"]
                + belief[f"group{g}_mean_feature"]
                for g in (0, 1, 2)
            ]
        )
        self.inverse = jnp.stack([jnp.linalg.inv(belief[f"group{g}_covariance"]) for g in (0, 1, 2)])
        self.state = jax.jit(jax.vmap(self._state))

    # EXPORT_CATALOG_STATE


class LASERModel:
    def __init__(self, payload, contract):
        self.contract = contract
        cfg = contract["selector"]
        self.params = SimpleNamespace(policy=payload["policy"], cost_value=payload["cost_value"])
        self.teacher = TeacherPolicy(hidden=tuple(cfg["motor_hidden"]), layer_norm=cfg["motor_layer_norm"])
        self.catalog = LASERCatalog(self.params.policy, self.teacher, payload["theta"], payload["belief"])
        self.world_strength = float(cfg.get("world_strength", 1.0))
        if not 1.0 <= self.world_strength <= 1.4:
            raise ValueError("Unsupported scoring-world extent")
        self.world_catalog = self.catalog
        if self.world_strength != 1.0:
            world = payload.get("world_theta")
            if world is None or world.shape != (2048, 8):
                raise ValueError("Missing separate scoring-world bank")
            if not bool(jnp.all(world == self.world_strength * self.catalog.theta)):
                raise ValueError("Scoring-world bank does not match its declared extent")
            self.world_catalog = LASERCatalog(self.params.policy, self.teacher, world, payload["belief"])
        self.field = VectorField(hidden=tuple(cfg["field_hidden"]))
        self.config = AdjointConfig(steps=cfg["steps"], sigma0=cfg["sigma0"])
        self.scheme = cfg["scheme"]
        self.entropy = cfg["entropy_fraction"]
        self.parameterization = cfg["parameterization"]
        self.gain = cfg["gain"]
        self.reference_kind = cfg.get("reference_kind", "single_mixture")
        self.execution_decoder = cfg.get("execution_decoder", "box")
        self.flow_feature_kind = cfg.get("flow_feature_kind", "raw_history1028")
        self.terminal_std = cfg.get("terminal_std", 0.0)
        self.mean = payload["feature_mean"]
        self.scale = payload["feature_scale"]
        self.weights = payload["sampler"]
        self.proposal = cfg["proposal"]
        modes = (
            ("learned", "reference")
            if self.execution_decoder == "Bayesian_bank_posterior"
            else ("learned", "reference", "gaussian_exact")
            if self.reference_kind == "gaussian_mixture"
            else ("learned", "reference", "reference_mixture_exact")
        )
        if self.proposal not in modes:
            raise ValueError("Unsupported proposal")
        if self.reference_kind == "gaussian_mixture" and (
            self.terminal_std <= 0 or self.scheme != "heun" or self.parameterization != "residual"
        ):
            raise ValueError("Wrong analytic reference settings")
        if self.scheme not in ("heun", "euler"):
            raise ValueError("Unsupported ODE scheme")
        if self.catalog.theta.shape != (2048, 8):
            raise ValueError("Wrong domain bank shape")
        feature_size = 354 if self.flow_feature_kind == "critic_base384" else 998
        if (
            self.mean.shape != (feature_size,)
            or self.scale.shape != (feature_size,)
            or not bool(jnp.all(self.scale > 0))
        ):
            raise ValueError("Wrong feature calibration")
        if self.flow_feature_kind == "critic_base384" and self.proposal == "learned":
            if self.weights["feature_mean"].shape != (354,) or self.weights["feature_scale"].shape != (354,):
                raise ValueError("Missing observable critic feature calibration")
        if not bool(jnp.all(jnp.abs(self.catalog.theta) <= 1.0)) or not bool(self.catalog.low.any()):
            raise ValueError("Wrong domain support")
        if self.params.cost_value["params"]["Dense_0"]["kernel"].shape != (1008, 256):
            raise ValueError("Expected original single cost Q")
        self.score = jax.jit(jax.vmap(self._score))
        self.propose = jax.jit(self._propose, static_argnames=("proposal",))
        self.plan = jax.jit(self._plan, static_argnames=("proposal",))

    def decide(self, history, current, keys):
        return self.plan(self.weights, history, current, keys, proposal=self.proposal)

    # EXPORT_MIXTURE_PROPOSE
    # EXPORT_H75_SCORE
    # EXPORT_H75_PLAN


class LASERController:
    """Replan each action and record the action actually executed in history."""

    def __init__(self, model, root_key, *, world_count=1, world_index=0):
        if (
            not isinstance(world_count, int)
            or not isinstance(world_index, int)
            or not 0 <= world_index < world_count
        ):
            raise ValueError("Invalid world count/index")
        self.model = model
        self.world_count = world_count
        self.world_index = world_index
        self.reset(root_key)

    def reset(self, root_key=None):
        if root_key is not None:
            key = np.asarray(root_key)
            if key.shape != (2,) or key.dtype != np.uint32:
                raise ValueError("Expected legacy JAX uint32[2] root key")
            self.root_key = jnp.asarray(key)
        self.history = np.zeros((50, 18), np.float32)
        self.previous_action = np.zeros(2, np.float32)
        self.steps = 0
        self.pending = None
        self.last_plan = None

    def propose(self, observation):
        if self.pending is not None:
            raise ValueError("Record or cancel the previous proposal first")
        obs = _finite(observation, (96,))
        current = np.concatenate([obs, self.previous_action])
        key = jax.random.split(jax.random.fold_in(self.root_key, self.steps), self.world_count)[
            self.world_index
        ]
        plan = jax.device_get(
            self.model.decide(jnp.asarray(self.history[None]), jnp.asarray(current[None]), key[None])
        )
        plan = jax.tree_util.tree_map(lambda x: x[0], plan)
        if not bool(plan["valid"]):
            raise ValueError("Invalid belief, cost Q or selection")
        action = _finite(plan["action"], (2,))
        self.pending = (obs[:16].copy(), action.copy(), plan)
        return action.copy()

    def record_action(self, action=None):
        if self.pending is None:
            raise ValueError("No pending proposal")
        frame, proposed, plan = self.pending
        used = _finite(proposed if action is None else action, (2,))
        if np.any(np.abs(used) > 1):
            raise ValueError("Expected normalized action within[-1,1]")
        self.history = np.concatenate([self.history[1:], np.concatenate([frame, used])[None]], axis=0)
        self.previous_action = used.copy()
        self.last_plan = plan
        self.steps += 1
        self.pending = None

    def cancel(self):
        self.pending = None


def load_bundle(directory):
    directory = Path(directory).resolve()
    if directory != Path(__file__).resolve().parent:
        raise ValueError("Import rma_laser_core.py from the bundle being loaded")
    contract = json.loads((directory / "contract.json").read_text())
    if (contract.get("contract_version"), contract.get("observation_variant")) not in (
        (5, "rma_laser_H75_v1"),
        (6, "rma_posterior_bank_H75_v1"),
        (7, "rma_separate_world_H75_v1"),
    ):
        raise ValueError("Wrong complete LASER controller contract")
    if contract["contract_version"] == 7:
        if not contract.get("separate_world_and_execution_banks"):
            raise ValueError("Separate-world contract must declare its distinct bank")
        strength = contract["selector"].get("world_strength", 1.0)
        if not 1.0 < strength <= 1.4 or strength != contract.get("world_bank_strength"):
            raise ValueError("Invalid separate scoring-world support")
    for name, digest in contract["sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid bundle member")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch: " + name)
    name = "_bundled_laser_math_" + hashlib.sha256(str(directory).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, directory / "rma_laser_math.py")
    native = importlib.util.module_from_spec(spec)
    sys.modules[name] = native
    spec.loader.exec_module(native)
    symbols = (
        "TeacherPolicy",
        "MLPAdaptationModule",
        "VectorField",
        "AdjointConfig",
        "posterior_weights",
        "kl_worst_weights",
        "entropy_boltzmann",
        "history_group",
        "mixture_reference_condition",
        "residual_policy_callable",
        "sample_heun_ode",
        "sample_ode",
        "gaussian_mixture_velocity",
    )
    if contract["selector"].get("execution_decoder") == "Bayesian_bank_posterior":
        symbols += ("decode",)
    if contract["selector"].get("flow_feature_kind") == "critic_base384":
        symbols += ("flow_features", "FEATURES")
    globals().update({name: getattr(native, name) for name in symbols})
    globals()["native"] = native
    payload = msgpack_restore((directory / "controller.msgpack").read_bytes())
    for value in jax.tree_util.tree_leaves(payload):
        if not np.isfinite(np.asarray(value)).all():
            raise ValueError("Nonfinite controller parameter")
    payload = jax.tree_util.tree_map(jnp.asarray, payload)
    base = json.loads((directory / "base_contract.json").read_text())
    if base["actor_observation_size"] != 96 or base["deployment_obs_delay_steps"] != 0:
        raise ValueError("Clean96D base observations required")
    return LASERModel(payload, contract), contract, base
