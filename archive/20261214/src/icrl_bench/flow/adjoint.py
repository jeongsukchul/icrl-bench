"""LASER lean-adjoint flow optimization with an externally supplied cost Q.

Numerics follow MIT-REALM/laser commit cff7ac92b7819503036ae762ff6e35f0bb523c1a,
laser/agents/laser.py. Copyright (c) 2026 REALM, MIT License; the pinned source
and license are credited in NOTICE and packaged assets/licenses/LASER.txt.

The caller supplies the decoder and existing critic. This module never creates
or updates a critic. Box support is the explicit RMA adaptation; ball projection
is also provided for direct parity with the official implementation.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn


@dataclass(frozen=True)
class AdjointConfig:
    steps: int = 10
    sigma0: float = 0.4
    inverse_temperature: float = 10.0
    clip_terminal_gradient: bool = True
    normalize_terminal_gradient: bool = True

    def __post_init__(self):
        if self.steps < 1 or self.sigma0 <= 0 or self.inverse_temperature <= 0:
            raise ValueError("Positive integration steps, sigma0 and inverse temperature required")


class _MLP(nn.Module):
    hidden: tuple = (512, 512, 512, 512)
    dimension: int = 8

    @nn.compact
    def __call__(self, x):
        widths = self.hidden + (self.dimension,)
        for i, width in enumerate(widths):
            x = nn.Dense(width, kernel_init=nn.initializers.variance_scaling(1.0, "fan_avg", "uniform"))(x)
            if i + 1 < len(widths):
                x = nn.gelu(x)
        return x


class VectorField(nn.Module):
    """Same GELU MLP and input ordering as official ActorVectorField."""

    hidden: tuple = (512, 512, 512, 512)
    dimension: int = 8

    @nn.compact
    def __call__(self, observations, actions, times=None):
        inputs = jnp.concatenate(
            [observations, actions] if times is None else [observations, actions, times], -1
        )
        return _MLP(self.hidden, self.dimension, name="MLP_0")(inputs)


def condition_from_reference(reference_variables, observation_size):
    """Expand the input layer so the initial conditional field equals reference."""
    from flax.core import unfreeze

    variables = jax.tree_util.tree_map(jnp.array, unfreeze(reference_variables))
    kernel = variables["params"]["MLP_0"]["Dense_0"]["kernel"]
    variables["params"]["MLP_0"]["Dense_0"]["kernel"] = jnp.concatenate(
        [jnp.zeros((observation_size, kernel.shape[-1]), kernel.dtype), kernel], 0
    )
    return variables


def project_box(x):
    return jnp.clip(x, -1.0, 1.0)


def project_ball(x, radius):
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    return jnp.where(norm > radius, x / (norm + 1e-8) * radius, x)


class TrainingPath(NamedTuple):
    states: object
    times: object
    endpoint: object
    unprojected_endpoint: object


def sample_training_path(reference, policy, observations, key, config, project=project_box):
    """Official regularized SDE, including its final noiseless reference step."""
    h = 1.0 / config.steps
    x0_key, key = jax.random.split(key, 2)
    x = jax.random.normal(x0_key, observations.shape[:-1] + (8,)) * config.sigma0
    noise_key, _ = jax.random.split(key)
    noise_keys = jax.random.split(noise_key, config.steps)

    def step(x, inputs):
        i, current_key = inputs
        t = i * h * jnp.ones_like(x[..., :1])
        sigma = config.sigma0 * jnp.sqrt(2 * (1 - t + h) / (t + h))
        noise = jax.random.normal(current_key, x.shape)

        def stochastic(_):
            velocity = policy(observations, x, t)
            return x + h * (2 * velocity - x / (t + h)) + jnp.sqrt(h) * sigma * noise

        def last(_):
            return x + h * reference(x, t)

        raw = jax.lax.cond(i == config.steps - 1, last, stochastic, operand=None)
        result = jax.lax.cond(i == config.steps - 1, project, lambda a: a, raw)
        return result, (x, t, raw)

    endpoint, (states, times, raw) = jax.lax.scan(step, x, (jnp.arange(config.steps), noise_keys))
    return TrainingPath(states, times, endpoint, raw[-1])


def terminal_cost_adjoint(gradient, config):
    """Cost minimization sign; matches official reward AM with reward=-cost."""
    if config.clip_terminal_gradient:
        norms = jnp.linalg.norm(gradient, axis=-1, keepdims=True)
        threshold = jnp.percentile(norms, 90.0)
        gradient = gradient * jnp.where(norms > threshold, threshold / jnp.maximum(norms, 1e-12), 1.0)
    if config.normalize_terminal_gradient:
        scale = jnp.mean(jnp.linalg.norm(gradient, axis=-1, keepdims=True))
        gradient = gradient / jax.lax.stop_gradient(jnp.maximum(scale, 1e-6))
    return jax.lax.stop_gradient(gradient * config.inverse_temperature)


def lean_adjoint(reference, states, times, terminal, config):
    """Backward Euler lean adjoint with the NONZERO reference-drift Jacobian."""
    h = 1.0 / config.steps

    def step(adjoint, inputs):
        x, t = inputs

        def drift(z):
            # The t+h argument and denominator match official compute_adjoint_targets.
            return 2 * reference(z, t + h) - z / (t + h)

        vjp = jax.vjp(drift, x)[1](adjoint)[0]
        adjoint = adjoint + h * vjp
        return adjoint, adjoint

    _, reversed_adjoint = jax.lax.scan(step, terminal, (states[::-1], times[::-1]))
    return jax.lax.stop_gradient(reversed_adjoint[::-1])


def matching_loss(reference, policy, observations, states, times, adjoints, config):
    """Official detached-target loss; no BPTT or second-order Q derivatives."""
    states, times, adjoints = jax.lax.stop_gradient((states, times, adjoints))
    h = 1.0 / config.steps
    sigmas = config.sigma0 * jnp.sqrt(2 * (1 - times + h) / (times + h))
    repeated = jnp.broadcast_to(observations, (config.steps,) + observations.shape)
    predicted = policy(repeated, states, times)
    baseline = jax.lax.stop_gradient(reference(states, times))
    residual = 2 * (predicted - baseline) / sigmas + sigmas * adjoints
    return jnp.mean(jnp.sum(jnp.sum(residual**2, -1), 0))


def sample_ode(reference, policy, observations, key, config, project=project_box):
    """Deployment is a deterministic ODE conditioned on sampled Gaussian noise."""
    _, noise_key = jax.random.split(key)
    x = jax.random.normal(noise_key, observations.shape[:-1] + (8,)) * config.sigma0

    def step(i, x):
        t = jnp.full(x.shape[:-1] + (1,), i / config.steps, dtype=x.dtype)
        return x + policy(observations, x, t) / config.steps

    raw = jax.lax.fori_loop(0, config.steps, step, x)
    return project(raw), raw
