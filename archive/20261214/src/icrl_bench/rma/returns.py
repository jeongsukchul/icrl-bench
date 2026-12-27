"""Rolling n-step critic targets; actor advantages remain GAE."""

import jax
import jax.numpy as jnp


def n_step_returns(rewards, values, bootstrap, discounts, truncation, *, discounting, n_steps):
    """Rolling min(n,T-t)-step returns in O(T log n), with legacy truncation.

    A truncation-masked row has target V_t, exactly as native GAE(lambda=1).
    Call with zero truncation for terminal-at-time-limit collision targets.
    Done cuts all future rewards/bootstrap, including across auto-resets.
    """
    if not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError("n_steps must be a positive static integer")
    if rewards.shape != values.shape or rewards.shape != discounts.shape or rewards.shape != truncation.shape:
        raise ValueError("Matching [time,environment] arrays required")
    length = rewards.shape[0]
    if length < 1 or bootstrap.shape != rewards.shape[1:]:
        raise ValueError("Nonempty time axis and matching bootstrap shape required")
    n = min(n_steps, length)
    mask = 1.0 - truncation.astype(rewards.dtype)
    b = mask * rewards + (1.0 - mask) * values
    a = discounting * discounts * mask

    def shift(x, offset, fill):
        if offset >= length:
            return jnp.full_like(x, fill)
        return jnp.concatenate([x[offset:], jnp.full((offset,) + x.shape[1:], fill, x.dtype)], axis=0)

    accumulated = jnp.zeros_like(b)
    multiplier = jnp.ones_like(a)
    offset, span, remaining = 0, 1, n
    while remaining:
        if remaining & 1:
            accumulated = accumulated + multiplier * shift(b, offset, 0.0)
            multiplier = multiplier * shift(a, offset, 1.0)
            offset += span
        remaining >>= 1
        if remaining:
            b, a = b + a * shift(b, span, 0.0), a * shift(a, span, 1.0)
            span *= 2
    future = jnp.concatenate([values, bootstrap[None]], axis=0)
    endpoint = jnp.minimum(jnp.arange(length) + n, length)
    return jax.lax.stop_gradient(accumulated + multiplier * future[endpoint])
