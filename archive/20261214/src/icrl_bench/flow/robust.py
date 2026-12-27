"""KL-constrained worst-world expectation and stable posterior weights."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp


class RobustWeights(NamedTuple):
    weights: object
    kl: object
    saturated: object
    valid: object


def kl_worst_weights(scores, log_prior, radius):
    """Exact finite-bank KL(w||p) worst expectation, arbitrary prior p.

    Supports zero prior mass and tied maximizers. Adaptive bracketing prevents
    a fixed inverse-temperature ceiling from missing rare, high-cost contexts.
    Invalid or unbracketed rows are flagged; no weight/logit clipping is used.
    """
    if isinstance(radius, (float, int)) and (not math.isfinite(radius) or radius < 0):
        raise ValueError("Nonnegative finite KL radius required")
    dtype = jnp.result_type(scores, log_prior, jnp.float32)
    scores, lp = jnp.broadcast_arrays(jnp.asarray(scores, dtype), jnp.asarray(log_prior, dtype))
    if scores.ndim < 1 or scores.shape[-1] < 1:
        raise ValueError("Nonempty hypothesis axis required")
    support = jnp.isfinite(lp)
    valid = (
        jnp.any(support, -1)
        & jnp.all(support | jnp.isneginf(lp), -1)
        & jnp.all(jnp.isfinite(scores), -1)
        & jnp.isfinite(radius)
        & (radius >= 0)
    )
    lp = jnp.where(valid[..., None], lp, 0.0)
    support = jnp.isfinite(lp)
    lp = jax.nn.log_softmax(lp, -1)
    scores = jnp.where(jnp.isfinite(scores), scores, 0.0)
    magnitude = jnp.max(jnp.where(support, jnp.abs(scores), 0.0), -1, keepdims=True)
    scaled = scores / jnp.where(magnitude > 0, magnitude, 1.0)
    top = jnp.max(jnp.where(support, scaled, -jnp.inf), -1, keepdims=True)
    centered = scaled - top
    width = jnp.max(jnp.where(support, jnp.abs(centered), 0.0), -1, keepdims=True)
    s = centered / jnp.where(width > 0, width, 1.0)
    best = support & (scaled == top)
    top_logmass = jax.scipy.special.logsumexp(jnp.where(best, lp, -jnp.inf), axis=-1)
    saturated = (radius >= -top_logmass) | (width[..., 0] == 0)

    def distribution(beta):
        lw = jax.nn.log_softmax(lp + beta[..., None] * s, -1)
        w = jnp.exp(lw)
        diff = jnp.where(support, lw, 0.0) - jnp.where(support, lp, 0.0)
        return w, jnp.maximum(jnp.sum(w * diff, -1), 0.0)

    initial = jnp.ones(scores.shape[:-1], scores.dtype)

    def expand(_, hi):
        _, kl = distribution(hi)
        return jnp.where((kl < radius) & ~saturated, hi * 2.0, hi)

    hi = jax.lax.fori_loop(0, 48, expand, initial)
    _, bracket_kl = distribution(hi)
    bracketed = (bracket_kl >= radius) | saturated | (radius == 0)

    def bisect(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) * 0.5
        _, kl = distribution(mid)
        return jnp.where(kl <= radius, mid, lo), jnp.where(kl > radius, mid, hi)

    lo, _ = jax.lax.fori_loop(0, 64, bisect, (jnp.zeros_like(hi), hi))
    w, _ = distribution(lo)
    top_weights = jax.nn.softmax(jnp.where(best, lp, -jnp.inf), -1)
    w = jnp.where(saturated[..., None], top_weights, w)
    force_prior = (jnp.asarray(radius) == 0) | (width[..., 0] == 0)
    w = jnp.where(force_prior[..., None], jnp.exp(lp), w)
    # x log x is evaluated safely at zero; no prior support can acquire mass.
    lw = jnp.log(jnp.where(w > 0, w, 1.0))
    safe_lp = jnp.where(support, lp, 0.0)
    kl = jnp.where(force_prior, 0.0, jnp.maximum(jnp.sum(jnp.where(w > 0, w * (lw - safe_lp), 0.0), -1), 0.0))
    return RobustWeights(w, kl, saturated, valid & bracketed)
