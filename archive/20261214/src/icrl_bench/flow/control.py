"""Preserve a fitted reference field while learning an adjoint control field."""

import jax.numpy as jnp


def path_control_kl(reference, policy, observations, states, times, config):
    """Discrete Gaussian transition KL, excluding the shared final ref step.

    Expectation over policy paths estimates training-SDE path KL and bounds
    that SDE's terminal KL for the same conditioning/projection. It is neither
    an action-space KL nor a bound on the separate deployment ODE's output KL.
    """
    h = 1.0 / config.steps
    sigma = config.sigma0 * jnp.sqrt(2 * (1 - times + h) / (times + h))
    repeated = jnp.broadcast_to(observations, (config.steps,) + observations.shape)
    difference = 2 * (policy(repeated, states, times) - reference(states, times)) / sigma
    per_transition = 0.5 * h * jnp.sum(difference**2, axis=-1)
    return jnp.sum(per_transition[:-1], axis=0)
