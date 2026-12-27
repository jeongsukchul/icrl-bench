"""Higher-order deployment integration, separate from the training SDE."""

import jax
import jax.numpy as jnp


def sample_heun_ode(policy, observations, key, config, project=lambda x: jnp.clip(x, -1.0, 1.0)):
    """Same Gaussian draws as LASER Euler, with an explicit trapezoidal step."""
    _, noise_key = jax.random.split(key)
    x = jax.random.normal(noise_key, observations.shape[:-1] + (8,)) * config.sigma0
    h = 1.0 / config.steps

    def step(i, current):
        t = jnp.full(current.shape[:-1] + (1,), i * h, dtype=current.dtype)
        first = policy(observations, current, t)
        prediction = current + h * first
        second = policy(observations, prediction, t + h)
        return current + 0.5 * h * (first + second)

    raw = jax.lax.fori_loop(0, config.steps, step, x)
    return project(raw), raw
