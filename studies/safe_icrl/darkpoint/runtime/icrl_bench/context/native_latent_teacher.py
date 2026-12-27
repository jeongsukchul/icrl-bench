"""A shared static-task encoder with an absolute-action constrained PPO teacher.

The public Point observation (23D) includes the agent's world position and
rotation. Only the hidden, task-constant layout is passed to the encoder.
Actor and both critics consume the same code; no raw-context critic bypass,
geometric action prior, or simulator correction is part of this model.
"""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from icrl_bench.rl.losses import compute_gae
from icrl_bench.rl.networks import GaussianPolicy, ValueNetwork, normal_entropy, normal_tanh_log_prob

CONTEXT_SIZE = 20
OBSERVATION_SIZE = 23
PUBLIC_SIZE = OBSERVATION_SIZE + 3
BUDGET_SCALE = 50.
# Pinned native observation order: accelerometer, velocimeter, gyro,
# magnetometer, world xy, world rotation matrix. Fixed scaling avoids
# changing the observation transform between collection and PPO likelihoods.
OBS_SCALE = (20.,) * 3 + (5.,) * 3 + (5.,) * 3 + (1.,) * 3 + (1.5,) * 2 + (1.,) * 9


@dataclass(frozen=True)
class Settings:
    context_mode: str = "latent"
    latent_dim: int = 32
    width: int = 128
    gamma: float = .99
    gae_lambda: float = .95
    cost_gae_lambda: float = .95
    clip: float = .2
    entropy_cost: float = .001
    value_cost: float = .5
    learning_rate: float = 3e-4
    grad_clip: float = .5
    init_log_std: float = -.5

    def __post_init__(self):
        if self.context_mode not in ("latent", "raw", "blind"):
            raise ValueError("Unknown teacher context mode")
        if self.latent_dim <= 0 or self.width <= 0:
            raise ValueError("Context and hidden widths must be positive")

    @property
    def code_size(self):
        return {"latent": self.latent_dim, "raw": CONTEXT_SIZE, "blind": 0}[self.context_mode]



@dataclass(frozen=True)
class TaskSettings(Settings):
    """Explicit dimensions for the common JAX task interface."""
    public_size: int = PUBLIC_SIZE
    context_size: int = CONTEXT_SIZE
    action_size: int = 2

    def __post_init__(self):
        super().__post_init__()
        if min(self.public_size, self.context_size, self.action_size) < 1:
            raise ValueError("Positive observation, context and action sizes required")

    @property
    def code_size(self):
        return {"latent": self.latent_dim, "raw": self.context_size, "blind": 0}[self.context_mode]


class TaskEncoder(nn.Module):
    latent_dim: int
    width: int

    @nn.compact
    def __call__(self, c):
        x = nn.elu(nn.Dense(self.width)(c))
        x = nn.elu(nn.Dense(self.width)(x))
        return nn.tanh(nn.Dense(self.latent_dim)(x))


def public_features(observation, remaining, initial, episode_fraction):
    obs = jnp.asarray(observation, jnp.float32)
    b = jnp.stack((remaining, initial), axis=-1).astype(jnp.float32) / BUDGET_SCALE
    return jnp.concatenate((jnp.clip(obs / jnp.asarray(OBS_SCALE, jnp.float32), -10., 10.),
                            jnp.clip(b, -10., 10.),
                            jnp.asarray(episode_fraction, jnp.float32)[..., None]), axis=-1)


def actor_module(settings):
    return GaussianPolicy(getattr(settings, "action_size", 2), (settings.width, settings.width), init_log_std=settings.init_log_std,
                          output_init_scale=.01)


def value_module(settings):
    return ValueNetwork((settings.width, settings.width), zero_output_init=True)


def initialize(key, settings):
    enc, actor, reward, cost = jax.random.split(key, 4)
    inputs = jnp.zeros((getattr(settings, "public_size", PUBLIC_SIZE) + settings.code_size,), jnp.float32)
    params = dict(actor=actor_module(settings).init(actor, inputs),
                  reward_value=value_module(settings).init(reward, inputs),
                  cost_value=value_module(settings).init(cost, inputs))
    if settings.context_mode == "latent":
        params["encoder"] = TaskEncoder(settings.latent_dim, settings.width).init(
            enc, jnp.zeros((getattr(settings, "context_size", CONTEXT_SIZE),), jnp.float32))
    return params


def encode_context(params, context, settings):
    if settings.context_mode == "latent":
        return TaskEncoder(settings.latent_dim, settings.width).apply(params["encoder"], context)
    if settings.context_mode == "raw":
        return context
    return jnp.zeros((*context.shape[:-1], 0), context.dtype)


def action_from_code(params, public, z, settings):
    """Same actor for true teacher z, nominal estimate, and FM samples."""
    return actor_module(settings).apply(params["actor"], jnp.concatenate((public, z), axis=-1))


def values_from_code(params, public, z, settings):
    x = jnp.concatenate((public, z), axis=-1)
    value = value_module(settings)
    return value.apply(params["reward_value"], x), value.apply(params["cost_value"], x)


def forward(params, public, context, settings):
    z = encode_context(params, context, settings)
    mean, logstd = action_from_code(params, public, z, settings)
    vr, vc = values_from_code(params, public, z, settings)
    return mean, jnp.broadcast_to(logstd, mean.shape), vr, vc


def make_actor(settings, deterministic=False):
    @jax.jit
    def act(params, public, context, key):
        mean, logstd, vr, vc = forward(params, public, context, settings)
        raw = mean if deterministic else mean + jnp.exp(logstd) * jax.random.normal(key, mean.shape)
        return jnp.tanh(raw), raw, normal_tanh_log_prob(mean, logstd, raw), mean, logstd, vr, vc
    return act


class Rollout(NamedTuple):
    # Time major. The invalid suffix after each completed task is padding.
    public: jax.Array
    context: jax.Array
    raw: jax.Array
    logprob: jax.Array
    mean: jax.Array
    logstd: jax.Array
    reward_value: jax.Array
    cost_value: jax.Array
    reward: jax.Array
    cost: jax.Array
    valid: jax.Array
    ended: jax.Array


class Targets(NamedTuple):
    reward_target: jax.Array
    cost_target: jax.Array
    reward_advantage: jax.Array
    cost_advantage: jax.Array


def masked_mean(x, mask):
    return jnp.sum(jnp.where(mask, x, 0.)) / jnp.maximum(jnp.sum(mask), 1.)


def masked_std(x, mask):
    return jnp.sqrt(masked_mean(jnp.square(x - masked_mean(x, mask)), mask))


def make_targets(settings):
    @jax.jit
    def targets(batch):
        discount = (batch.valid & ~batch.ended).astype(jnp.float32)
        boot = jnp.zeros_like(batch.reward_value[0])
        trunc = jnp.zeros_like(batch.ended)
        rt, ra = compute_gae(batch.reward, batch.reward_value, boot, discount, trunc,
                             gae_lambda=settings.gae_lambda, discounting=settings.gamma)
        ct, ca = compute_gae(batch.cost, batch.cost_value, boot, discount, trunc,
                             gae_lambda=settings.cost_gae_lambda, discounting=1.)
        # Center both advantages; use the SAME reward scale, preserving the
        # dual's reward-to-cost units instead of normalizing cost independently.
        scale = jnp.maximum(masked_std(ra, batch.valid), .1)
        ra = (ra - masked_mean(ra, batch.valid)) / scale
        ca = (ca - masked_mean(ca, batch.valid)) / scale
        return Targets(*[jnp.where(batch.valid, x, 0.) for x in (rt, ct, ra, ca)])
    return targets


def exact_kl(mean0, logstd0, mean, logstd):
    return jnp.sum(logstd - logstd0 + .5 * (
        jnp.exp(2. * (logstd0 - logstd)) + jnp.square(mean0 - mean) * jnp.exp(-2. * logstd) - 1.), -1)


def make_optimizer(settings):
    return optax.chain(optax.clip_by_global_norm(settings.grad_clip), optax.adam(settings.learning_rate))


def make_epoch(settings, optimizer):
    """One shuffled PPO epoch; padding never contributes to loss or Adam."""
    def loss(params, batch, target, mask, multiplier):
        mean, logstd, vr, vc = forward(params, batch.public, batch.context, settings)
        logp = normal_tanh_log_prob(mean, logstd, batch.raw)
        ratio = jnp.exp(logp - batch.logprob)
        a = (target.reward_advantage - multiplier * target.cost_advantage) / (1. + multiplier)
        pl = -masked_mean(jnp.minimum(ratio * a, jnp.clip(ratio, 1. - settings.clip, 1. + settings.clip) * a), mask)
        rv = .5 * masked_mean(jnp.square(target.reward_target - vr), mask)
        cv = .5 * masked_mean(jnp.square(target.cost_target - vc), mask)
        entropy = masked_mean(normal_entropy(logstd), mask)
        total = pl + settings.value_cost * (rv + cv) - settings.entropy_cost * entropy
        return total, jnp.stack((total, pl, rv, cv, entropy,
                                masked_mean(batch.logprob - logp, mask),
                                masked_mean(jnp.abs(ratio - 1.) > settings.clip, mask)))

    @jax.jit
    def run(params, optimizer_state, flat_batch, flat_target, indices, masks, multiplier):
        def minibatch(carry, row):
            p, s = carry
            idx, mask = row
            def update(_):
                b, t = jax.tree.map(lambda x: x[idx], flat_batch), jax.tree.map(lambda x: x[idx], flat_target)
                (_, info), grads = jax.value_and_grad(loss, has_aux=True)(p, b, t, mask, multiplier)
                changes, state = optimizer.update(grads, s, p)
                return (optax.apply_updates(p, changes), state), (info, jnp.float32(mask.sum()))
            def skip(_):
                return (p, s), (jnp.zeros((7,), jnp.float32), jnp.float32(0.))
            return jax.lax.cond(mask.any(), update, skip, operand=None)
        (params, state), (info, counts) = jax.lax.scan(minibatch, (params, optimizer_state), (indices, masks))
        avg = (info * counts[:, None]).sum(0) / jnp.maximum(counts.sum(), 1.)
        return params, state, avg
    return run


def make_policy_audit(settings):
    @jax.jit
    def audit(params, batch):
        mean, logstd, _, _ = forward(params, batch.public, batch.context, settings)
        logprob = normal_tanh_log_prob(mean, logstd, batch.raw)
        return (masked_mean(exact_kl(batch.mean, batch.logstd, mean, logstd), batch.valid),
                jnp.max(jnp.where(batch.valid, jnp.abs(logprob - batch.logprob), 0.)))
    return audit


def permutations(valid, batch_size, epochs, rng):
    ids = np.flatnonzero(valid.ravel())
    n = ((valid.size + batch_size - 1) // batch_size) * batch_size
    if not len(ids):
        raise RuntimeError("No valid PPO transitions")
    for _ in range(epochs):
        shuffled = np.zeros(n, np.int32)
        shuffled[:len(ids)] = rng.permutation(ids).astype(np.int32)
        mask = np.arange(n) < len(ids)
        yield shuffled.reshape(-1, batch_size), mask.reshape(-1, batch_size)


def flatten(x):
    return x.reshape((-1, *x.shape[2:]))
