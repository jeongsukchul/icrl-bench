"""Advantage estimates shared by the latent Teacher and PPO Student."""

import jax
import jax.numpy as jnp


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    bootstrap_value: jax.Array,
    discounts: jax.Array,
    truncation: jax.Array,
    *,
    gae_lambda: float = 0.95,
    discounting: float = 0.99,
) -> tuple[jax.Array, jax.Array]:
    """Generalized advantage estimation for arrays shaped ``[T, B]``."""
    truncation_mask = 1.0 - truncation.astype(jnp.float32)
    values_t_plus_1 = jnp.concatenate([values[1:], bootstrap_value[None, :]], axis=0)
    termination = 1.0 - discounts
    deltas = rewards + discounting * (1.0 - termination) * values_t_plus_1 - values
    deltas = deltas * truncation_mask

    def scan_step(acc, inputs):
        delta, discount, trunc = inputs
        acc = delta + discounting * discount * trunc * gae_lambda * acc
        return acc, acc

    _, advantages = jax.lax.scan(
        scan_step,
        jnp.zeros_like(bootstrap_value),
        (deltas, discounts, truncation_mask),
        reverse=True,
    )
    targets = advantages + values
    return jax.lax.stop_gradient(targets), jax.lax.stop_gradient(advantages)
