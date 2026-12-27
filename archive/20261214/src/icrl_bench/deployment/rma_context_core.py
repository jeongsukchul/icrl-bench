"""Standalone JAX RMA option-Q inference. No simulator, Flax or actuator calls.

Inputs are the clean normalized 96D observation. History pairs are causal and
oldest first. A fixed JOINT parameter bank represents physical hypotheses;
execution contexts are compared over the SAME bank. No true parameters enter
this API. Q targets were a 64-step option followed by 960 nominal steps; the
controller itself replans every 64 steps.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def _finite(value, shape):
    value = np.asarray(value, np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Expected finite input with shape " + str(shape))
    return value


def _dense(x, p):
    return x @ p["kernel"] + p["bias"]


def _mlp(x, p, activation, final=None):
    for i in range(len(p)):
        x = _dense(x, p["Dense_" + str(i)])
        if i < len(p) - 1:
            x = activation(x)
    return x if final is None else final(x)


def _head(x, p):
    for i in range(3):
        x = jax.nn.elu(_dense(x, p["Dense_" + str(i)]))
    return _dense(x, p["out"])[..., 0]


class ContextModel:
    def __init__(self, weights, contract, risk_module):
        self.contract = contract
        self.risk_module = risk_module
        tree = {}
        for name, array in weights.items():
            node = tree
            parts = name.split("/")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = jnp.asarray(array)
        self.weights = tree
        self._validate()
        self.action = jax.jit(self._action)
        self.plan = jax.jit(self._plan)
        self.values = jax.jit(self._values)

    def _validate(self):
        w = self.weights

        def dense(p, inputs, outputs):
            assert p["kernel"].shape == (inputs, outputs)
            assert p["bias"].shape == (outputs,)
            assert set(p) == {"kernel", "bias"}

        for name, sizes in [
            ("adapter", (900, 256, 128, 8)),
            ("encoder", (8, 256, 128, 8)),
            ("motor", (106, 256, 256, 256, 2)),
        ]:
            p = w[name]
            assert set(p) == {"Dense_" + str(i) for i in range(len(sizes) - 1)}
            for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
                dense(p["Dense_" + str(i)], a, b)
        q = w["q"]
        assert set(q) == {"reward_h1", "reward_h2", "cost_h1", "cost_h2", "reward", "cost"}
        for kind in ("reward", "cost"):
            dense(q[kind + "_h1"], 900, 256)
            dense(q[kind + "_h2"], 256, 128)
            p = q[kind]
            assert set(p) == {"Dense_0", "Dense_1", "Dense_2", "out"}
            dense(p["Dense_0"], 276, 256)
            dense(p["Dense_1"], 256, 256)
            dense(p["Dense_2"], 256, 256)
            dense(p["out"], 256, 1)
        assert w["theta"].shape == w["encoded"].shape == (2048, 8)
        assert w["feature_predictions"].shape == (3, 2048, 8)
        assert w["feature_inverse"].shape == (3, 8, 8)
        assert float(w["reward_std"]) > 0
        assert float(w["likelihood_precision"]) >= 0
        index = self.contract["domain_names"].index("tire_p_dy1")
        self.low = w["theta"][:, index] <= -0.5
        assert bool(self.low.any())

    def _infer(self, history):
        return _mlp(history.reshape(900), self.weights["adapter"], jax.nn.elu)

    def _posterior(self, history, inferred):
        length = jnp.count_nonzero(jnp.any(history != 0, axis=-1))
        group = jnp.where(length == 0, 0, jnp.where(length <= 16, 1, 2))
        error = inferred[None] - self.weights["feature_predictions"][group]
        score = -0.5 * jnp.einsum("ki,ij,kj->k", error, self.weights["feature_inverse"][group], error)
        return self.risk_module.posterior_weights(self.weights["likelihood_precision"] * score)

    def _propose(self, history, key):
        inferred = self._infer(history)
        post = self._posterior(history, inferred)
        k1, k2, k3 = jax.random.split(key, 3)
        index = jax.random.categorical(k1, post.log_weights)
        tail = jax.random.categorical(k2, jax.nn.log_softmax(jnp.where(self.low, post.log_weights, -jnp.inf)))
        prior = jax.random.randint(k3, (), 0, 2048)
        encoded = self.weights["encoded"]
        contexts = jnp.stack(
            [
                inferred,
                inferred,
                jnp.exp(post.log_weights) @ encoded,
                encoded[index],
                encoded[tail],
                encoded[prior],
            ]
        )
        return contexts, post

    def _values(self, history, current, contexts, held, duration):
        assert history.shape == (50, 18) and current.shape == (98,)
        assert contexts.shape == (6, 8) and held.shape == duration.shape == (6,)
        w = self.weights
        inferred = self._infer(history)
        q = w["q"]
        trunks = {
            kind: jax.nn.elu(
                _dense(jax.nn.elu(_dense(history.reshape(900), q[kind + "_h1"])), q[kind + "_h2"])
            )
            for kind in ("reward", "cost")
        }
        effective = jnp.where(held[:, None], contexts, inferred[None])

        def block(pair):
            theta, encoded = pair

            def bc(x):
                return jnp.broadcast_to(x, (6, 256, x.shape[-1]))

            difference = effective[:, None] - encoded[None]
            x = jnp.concatenate(
                [
                    bc(current),
                    bc(inferred),
                    bc(effective[:, None]),
                    bc(theta[None]),
                    bc(encoded[None]),
                    difference,
                    difference**2,
                    jnp.broadcast_to(held[:, None, None], (6, 256, 1)).astype(jnp.float32),
                    jnp.broadcast_to(duration[:, None, None] / 64.0, (6, 256, 1)),
                ],
                axis=-1,
            )
            r = _head(
                jnp.concatenate([jnp.broadcast_to(trunks["reward"], (6, 256, 128)), x], -1), q["reward"]
            )
            c = _head(jnp.concatenate([jnp.broadcast_to(trunks["cost"], (6, 256, 128)), x], -1), q["cost"])
            return r * w["reward_std"] + w["reward_mean"], c

        r, c = jax.lax.map(block, (w["theta"].reshape(8, 256, 8), w["encoded"].reshape(8, 256, 8)))
        return (
            jnp.transpose(r, (1, 0, 2)).reshape(6, 2048),
            jnp.transpose(c, (1, 0, 2)).reshape(6, 2048),
            inferred,
        )

    def _plan(self, history, current, key):
        contexts, post = self._propose(history, key)
        held = jnp.asarray([False] + [True] * 5)
        duration = jnp.where(held, 64, 0)
        reward, logits, _ = self._values(history, current, contexts, held, duration)
        cost = jax.nn.sigmoid(logits + self.weights["collision_intercept"])
        worst = self.risk_module.kl_worst_weights(cost, post.log_weights, 0.1)
        risks = jnp.sum(cost * worst.weights, axis=-1)
        choice = jnp.argmin(risks)
        valid = (
            post.valid & jnp.all(worst.valid) & jnp.all(jnp.isfinite(reward)) & jnp.all(jnp.isfinite(cost))
        )
        return dict(
            context=contexts[choice],
            held=choice != 0,
            choice=choice,
            valid=valid,
            risk=risks[choice],
            ESS=1 / jnp.sum(jnp.exp(2 * post.log_weights)),
            KL=worst.kl[choice],
        )

    def _action(self, history, current, context, held):
        latent = jnp.where(held, context, self._infer(history))
        return _mlp(jnp.concatenate([current, latent]), self.weights["motor"], jnp.tanh, jnp.tanh)


class ContextController:
    """Commit history and context only after recording the executed action.

    root_key is the original two-uint32 JAX PRNG key. world_count/world_index
    support exact replay of a row from batched simulation. Single-car inference
    normally uses world_count=1 and world_index=0. reset also resets the PRNG
    schedule unless a different root_key is supplied.
    """

    def __init__(self, model, root_key, *, world_count=1, world_index=0):
        if not 0 <= world_index < world_count:
            raise ValueError("Invalid world index")
        self.model = model
        self.world_count, self.world_index = int(world_count), int(world_index)
        self.reset(root_key)

    def reset(self, root_key=None):
        if root_key is not None:
            key = np.asarray(root_key)
            if key.shape != (2,) or key.dtype != np.uint32:
                raise ValueError("root_key must contain two uint32 words")
            self.root_key = jnp.asarray(key)
        self.history = np.zeros((50, 18), np.float32)
        self.previous_action = np.zeros(2, np.float32)
        self.context = np.zeros(8, np.float32)
        self.held = False
        self.steps = 0
        self.pending = None
        self.last_plan = None

    def propose(self, base_observation):
        if self.pending is not None:
            raise ValueError("Record or cancel the previous proposal first")
        obs = _finite(base_observation, (96,))
        current = np.concatenate([obs, self.previous_action])
        plan = None
        context, held = self.context, self.held
        if self.steps % 64 == 0:
            key = jax.random.split(jax.random.fold_in(self.root_key, self.steps // 64), self.world_count)[
                self.world_index
            ]
            plan = jax.device_get(self.model.plan(jnp.asarray(self.history), jnp.asarray(current), key))
            if not bool(plan["valid"]):
                raise ValueError("Invalid belief/Q/robust optimization; no implicit fallback")
            context, held = plan["context"], bool(plan["held"])
        action = _finite(
            self.model.action(
                jnp.asarray(self.history), jnp.asarray(current), jnp.asarray(context), jnp.asarray(held)
            ),
            (2,),
        )
        self.pending = (obs[:16].copy(), action.copy(), plan)
        return action.copy()

    def record_action(self, action=None):
        if self.pending is None:
            raise ValueError("No pending observation/action pair")
        frame, proposed, plan = self.pending
        used = _finite(proposed if action is None else action, (2,))
        if np.any(np.abs(used) > 1):
            raise ValueError("Expected normalized action in [-1,1]")
        if plan is not None:
            self.context = np.asarray(plan["context"]).copy()
            self.held = bool(plan["held"])
            self.last_plan = plan
        self.history = np.concatenate([self.history[1:], np.concatenate([frame, used])[None]], axis=0)
        self.previous_action = used.copy()
        self.steps += 1
        self.pending = None

    def cancel(self):
        self.pending = None


def load_bundle(directory):
    directory = Path(directory)
    contract = json.loads((directory / "contract.json").read_text())
    if (contract.get("contract_version"), contract.get("observation_variant")) != (
        4,
        "rma_context_option_Q_v1",
    ):
        raise ValueError("Wrong context-controller contract")
    for name, digest in contract["sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid bundle member name")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Context bundle checksum mismatch: " + name)
    with np.load(directory / "controller_weights.npz", allow_pickle=False) as source:
        weights = {k: source[k].copy() for k in source.files}
    if any(not np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Nonfinite controller weights")
    spec = importlib.util.spec_from_file_location("bundled_context_risk", directory / "rma_context_risk.py")
    risk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(risk)
    base = json.loads((directory / "base_contract.json").read_text())
    if base["actor_observation_size"] != 96 or base["deployment_obs_delay_steps"] != 0:
        raise ValueError("Clean96D base contract required")
    return ContextModel(weights, contract, risk), contract, base
