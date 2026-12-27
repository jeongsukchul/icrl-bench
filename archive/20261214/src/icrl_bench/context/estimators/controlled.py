"""Experiment C. A public list of possible destinations and a causal survivor mask."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from icrl_bench.context.estimators.native_direct_z import (
    GaussianHead,
    PointHead,
    Velocity,
    decode,
    gaussian_nll,
    samples,
)
from icrl_bench.context.native_latent_teacher import encode_context

SIGNS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], np.float32)
METHODS = ("point", "gaussian", "fm", "tilt", "oracle")


def layouts(xy, hazards):
    goals = np.asarray(xy, np.float32)[..., None, :] * SIGNS
    h = np.broadcast_to(np.asarray(hazards, np.float32), (*goals.shape[:-1], 8, 2))
    return np.concatenate((goals[..., None, :], h), axis=-2)


def prior(groups, count):
    """Paired public subsets containing the truth, sampled without replacement."""
    order = groups
    return np.sum(np.eye(4, dtype=bool)[order[:, :count]], axis=1).astype(bool)


def condition(xy, mask):
    return jnp.concatenate(((xy - 0.7) * 4, mask.astype(jnp.float32)), axis=-1)


def train(cfg, ref, settings, seed):
    key = jax.random.PRNGKey(seed)

    def target(xy):
        goals = xy[:, None, :] * jnp.asarray(SIGNS)
        hazards = jnp.broadcast_to(jnp.array(cfg["hazards"]), (len(xy), 4, 8, 2))
        c = jnp.concatenate((goals[:, :, None, :], hazards), 2).reshape(len(xy), 4, 18) / 1.5
        return encode_context(ref, c, settings)

    low, high = cfg["train_range"]
    catalog = target(jax.random.uniform(jax.random.fold_in(key, 99), (4096, 2), minval=low, maxval=high))
    mu = catalog.mean((0, 1))
    sd = jnp.maximum(catalog.std((0, 1)), 0.05)
    d = len(mu)
    x = jnp.zeros(6)
    p = dict(
        point=PointHead(d).init(jax.random.fold_in(key, 1), x),
        gaussian=GaussianHead(d).init(jax.random.fold_in(key, 2), x),
        fm=Velocity(d).init(jax.random.fold_in(key, 3), jnp.zeros(d), jnp.zeros(1), x),
    )
    optimizer = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(5e-4))
    state = optimizer.init(p)
    masks = jnp.array([[bool(i & (1 << j)) for j in range(4)] for i in range(1, 16)])
    n = cfg["batch"]

    def step(carry, i):
        params, state = carry
        a, b, c, e, f = jax.random.split(jax.random.fold_in(key, i + 1000), 5)
        xy = jax.random.uniform(a, (n, 2), minval=low, maxval=high)
        mask = masks[jax.random.randint(b, (n,), 0, len(masks))]
        choice = jax.random.categorical(c, jnp.where(mask, 0.0, -jnp.inf))
        y = (target(xy)[jnp.arange(n), choice] - mu) / sd
        cond = condition(xy, mask)
        noise = jax.random.normal(e, y.shape)
        t = jax.random.uniform(f, (n, 1))

        def loss(p):
            point = PointHead(d).apply(p["point"], cond)
            mean, std = GaussianHead(d).apply(p["gaussian"], cond)
            v = Velocity(d).apply(p["fm"], (1 - t) * noise + t * y, t, cond)
            losses = jnp.stack(
                (
                    jnp.mean((point - y) ** 2),
                    gaussian_nll(y, mean, std).mean(),
                    jnp.mean((v - y + noise) ** 2),
                )
            )
            return losses.sum(), losses

        (_, losses), g = jax.value_and_grad(loss, has_aux=True)(params)
        updates, state = optimizer.update(g, state, params)
        return (optax.apply_updates(params, updates), state), losses

    (p, _), losses = jax.jit(lambda p, s: jax.lax.scan(step, (p, s), jnp.arange(cfg["updates"])))(p, state)
    if not np.isfinite(np.asarray(losses)).all():
        raise FloatingPointError("Nonfinite estimator training")
    return dict(heads=p, stats=dict(z_mean=mu, z_std=sd)), np.asarray(losses)


def propose(model, xy, mask, noise, nfe):
    x = condition(xy, mask)
    outputs = []
    for name in ("point", "gaussian", "fm"):
        z = samples(dict(head=model["heads"][name]), "nominal" if name == "point" else name, x, noise, nfe)
        outputs.append(decode(z, model["stats"])[0])
    return jnp.stack(outputs)
