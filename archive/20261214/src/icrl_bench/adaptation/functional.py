"""Exact functional frozen RMA with an encoded latent z8."""

import jax
import jax.numpy as jnp
from flax import linen as nn

from icrl_bench.rma.adapter import adapter_architecture, adapter_frame_widths, adapter_history_length, make_adapter
from icrl_bench.rma.context import PHYSICAL_CONTEXT_DIMENSIONS, simnorm, standardize_vehicle_context
from icrl_bench.rma.models import PAIR


def dense(p, x, i):
    layer = p[f"Dense_{i}"]
    return x @ layer["kernel"] + layer["bias"]


def encode(params, theta, *, simnorm_dim=None):
    policy = params["policy"]["teacher"]["params"]

    width = policy["encoder"]["Dense_0"]["kernel"].shape[0]
    if theta.shape[-1] != width or width not in PHYSICAL_CONTEXT_DIMENSIONS:
        raise ValueError("Physical context must match the frozen encoder input width")
    normalization = params.get("vehicle_context_normalization")
    if normalization is not None:
        theta = standardize_vehicle_context(theta, **normalization)
    p = policy["encoder"]
    logits = dense(p, jax.nn.elu(dense(p, jax.nn.elu(dense(p, theta, 0)), 1)), 2)
    if simnorm_dim is not None:
        return simnorm(logits, simnorm_dim)
    return jnp.where(params.get("bounded_context", True), jnp.tanh(logits), logits)


def scalar_cost_matrix(parameters, current, history, contexts, actions):
    """One reused Q, [action candidates, world hypotheses]; encoded z8."""
    p = parameters["params"]
    w = p["Dense_0"]["kernel"]
    width = contexts.shape[-1]
    if w.ndim != 2 or w.shape[0] != 1008 or width != 8:
        raise ValueError("Expected one z8-conditioned Student Q1008")
    start = 98 + width
    base = current @ w[:98] + history.reshape(900) @ w[start + 2 :] + p["Dense_0"]["bias"]
    first = base[None, None] + (actions @ w[start : start + 2])[:, None] + (contexts @ w[98:start])[None]
    return finish_cost(p, first)


def scalar_history_values(parameters, current, history, contexts):
    """Score candidate contexts with one state-value critic on the same history."""
    p = parameters["params"]
    weights = p["Dense_0"]["kernel"]
    start = current.shape[-1]
    stop = start + contexts.shape[-1]
    past = history.reshape(-1)
    if weights.ndim != 2 or weights.shape[0] != stop + past.shape[0]:
        raise ValueError("State-value inputs do not match the frozen critic")
    base = current @ weights[:start] + past @ weights[stop:] + p["Dense_0"]["bias"]
    return finish_cost(p, base[None] + contexts @ weights[start:stop])


def nominal(params, history, *, simnorm_dim=None):
    adapter = params["policy"]["adapter"]
    steps = adapter_history_length(adapter)
    if history.ndim < 2 or history.shape[-1] != PAIR or history.shape[-2] < steps:
        raise ValueError(f"The adapter requires at least {steps} causal history pairs of width {PAIR}")
    module = make_adapter(
        adapter_architecture(adapter), history_length=steps, simnorm_dim=simnorm_dim,
        frame_widths=adapter_frame_widths(adapter),
    )
    return module.apply(adapter, history[..., -steps:, :])


def motor(params, current, context):
    p = params["policy"]["teacher"]["params"]["motor"]
    x = jnp.concatenate([current, context], -1)
    for i in range(3):
        x = jnp.tanh(dense(p, x, i))
    return dense(p, x, 3), jnp.clip(p["log_std"], -5.0, 2.0) + jnp.log(params.get("motor_noise_scale", 1.0))


def finish_cost(p, x):
    for i in range(3):
        if i:
            x = dense(p, x, i)
        if f"LayerNorm_{i}" in p:
            x = nn.LayerNorm().apply({"params": p[f"LayerNorm_{i}"]}, x)
        x = jnp.tanh(x)
    return dense(p, x, 3)[..., 0]


def cost_q(parameters, features):
    p = parameters["params"]
    return finish_cost(p, dense(p, features, 0))


def cost_heads(parameters, features):
    if parameters["params"]["Dense_0"]["kernel"].shape[0] != 8:
        raise ValueError("Expected eight independently learned critic heads")
    return jax.vmap(cost_q, in_axes=(0, None))(parameters, features)


def candidate_cost_heads(parameters, current, history, contexts, actions):
    """Output[heads,candidates,worlds]; reuse the900D history affine term."""

    def one(parameters):
        p = parameters["params"]
        w = p["Dense_0"]["kernel"]
        base = current @ w[:98] + history.reshape(900) @ w[108:] + p["Dense_0"]["bias"]
        first = base[None, None] + (actions @ w[106:108])[:, None] + (contexts @ w[98:106])[None]
        return finish_cost(p, first)

    return jax.vmap(one)(parameters)


def aggregate_heads(values, reduction):
    if values.shape[0] != 8:
        raise ValueError("Reduction axis0 must contain eight critic heads")
    if reduction == "min":
        return jnp.min(values, axis=0)
    if reduction == "mean":
        return jnp.mean(values, axis=0)
    raise ValueError("Only the neural ensemble axis may be min/mean reduced")


def features(current, world_context, action, history):
    return jnp.concatenate([current, world_context, action, history.reshape(history.shape[:-2] + (900,))], -1)
