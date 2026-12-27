"""Causal inference of frozen XLand task codes from public chunks."""

import flax.linen as nn
import jax
import jax.numpy as jnp

METHODS = ("det", "gaussian", "gmm", "fm")
D = 64


class History(nn.Module):
    @nn.compact
    def __call__(self, tokens, valid):
        t = tokens.shape[1]
        x = nn.Dense(D)(tokens) + self.param("position", nn.initializers.normal(0.02), (1, t, D))
        allowed = jnp.tril(jnp.ones((t, t), bool))[None, None] & valid[:, None, None, :]
        for _ in range(2):
            h = nn.LayerNorm()(x)
            x = x + nn.MultiHeadDotProductAttention(num_heads=4)(h, mask=allowed)
            x = x + nn.Dense(D)(nn.gelu(nn.Dense(2 * D)(nn.LayerNorm()(x))))
        return nn.LayerNorm()(x)


class Head(nn.Module):
    method: str

    @nn.compact
    def __call__(self, h, z=None, t=None):
        if self.method == "fm":
            h = jnp.concatenate((h, z, t, jnp.sin(t * jnp.pi), jnp.cos(t * jnp.pi)), axis=-1)
        for _ in range(2):
            h = nn.silu(nn.Dense(128)(h))
        if self.method in ("det", "fm"):
            return nn.Dense(D)(h)
        m = 4 if self.method == "gmm" else 1
        y = nn.Dense(m * (2 * D + 1))(h).reshape((*h.shape[:-1], m, 2 * D + 1))
        return jax.nn.log_softmax(y[..., 0], axis=-1), y[..., 1 : D + 1], jnp.clip(y[..., D + 1 :], -5.0, 2.0)


def init(key, method, seq, mask):
    a, b = jax.random.split(key)
    hist = History().init(a, seq, mask)
    h = jnp.zeros((*seq.shape[:-1], D))
    return hist, Head(method).init(b, h, h, h[..., :1])


def loss(params, method, x, mask, target, key):
    h = History().apply(params[0], x, mask)
    return head_loss(params[1], method, h, mask, target, key)


def head_loss(head_params, method, h, mask, target, key):
    apply = Head(method).apply
    y = target[:, None, :]
    if method == "fm":
        a, b = jax.random.split(key)
        noise = jax.random.normal(a, h.shape)
        t = jax.random.uniform(b, (*h.shape[:-1], 1))
        v = apply(head_params, h, (1 - t) * noise + t * y, t)
        err = ((v - (y - noise)) ** 2).mean(-1)
    elif method == "det":
        err = ((apply(head_params, h) - y) ** 2).mean(-1)
    else:
        logw, mu, ls = apply(head_params, h)
        logp = -0.5 * ((y[..., None, :] - mu) * jnp.exp(-ls)) ** 2 - ls - 0.5 * jnp.log(2 * jnp.pi)
        err = -jax.scipy.special.logsumexp(logw + logp.sum(-1), axis=-1) / D
    return (err * mask).sum() / mask.sum()


def draw(head_params, method, h, key, nfe=32):
    apply = Head(method).apply
    if method == "det":
        return apply(head_params, h)
    a, b = jax.random.split(key)
    noise = jax.random.normal(a, h.shape)
    if method == "fm":

        def step(i, z):
            t = jnp.full((*h.shape[:-1], 1), i / nfe)
            return z + apply(head_params, h, z, t) / nfe

        return jax.lax.fori_loop(0, nfe, step, noise)
    logw, mu, ls = apply(head_params, h)
    idx = jax.random.categorical(b, logw)
    return jnp.take_along_axis(mu + jnp.exp(ls) * noise[..., None, :], idx[..., None, None], axis=-2)[
        ..., 0, :
    ]


def predictor(method):
    def predict(inference, tokens, mask, i, key):
        params, mean, std = inference
        h = History().apply(params[0], tokens[None], mask[None])[0, i]
        return jnp.clip(mean + std * draw(params[1], method, h, key), -1, 1)

    return predict
