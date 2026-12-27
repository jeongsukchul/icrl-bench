"""Finite-logit shift-invariant normalization; never floor finite log weights."""

import jax
import jax.numpy as jnp

REGULARIZER_INITIAL = 1e-5
REGULARIZER_MIN = 1e-12
REGULARIZER_MAX = 1e-6


def masked_log_softmax(logits, axis=-1):
    logits = jnp.asarray(logits)
    finite = jnp.isfinite(logits)
    positive_inf = jnp.isposinf(logits)
    any_positive_inf = jnp.any(positive_inf, axis=axis, keepdims=True)
    any_finite = jnp.any(finite, axis=axis, keepdims=True)
    clean = jnp.where(finite, logits, -jnp.inf)
    # Avoid evaluating log_softmax on an entirely invalid row. The eventual
    # all-invalid result is all -inf => zero importance weights, never NaN.
    clean = jnp.where(any_finite, clean, jnp.zeros_like(clean))
    normalized = jax.nn.log_softmax(clean, axis=axis)
    normalized = jnp.where(any_finite, normalized, -jnp.inf)
    # Limiting distribution when positive infinities exist: equal mass only
    # on those entries. NaNs and negative infinities are excluded.
    count = jnp.maximum(jnp.sum(positive_inf, axis=axis, keepdims=True), 1)
    inf_normalized = jnp.where(positive_inf, -jnp.log(count.astype(logits.dtype)), -jnp.inf)
    return jnp.where(any_positive_inf, inf_normalized, normalized)


def next_regularizer(current, success):
    # Initial 1e-5 is an explicit initialization-only exception. All returned
    # post-update values lie in [1e-12, 1e-6], on BOTH success and failure.
    proposed = jnp.where(success, 0.5 * current, 10.0 * current)
    return jnp.clip(proposed, REGULARIZER_MIN, REGULARIZER_MAX)
