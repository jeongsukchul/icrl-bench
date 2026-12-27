"""Adjoint Matching for frozen FM and DSRL Brownian reference processes."""

import jax
import jax.numpy as jnp
from flax import linen as nn


class Control(nn.Module):
    dimension: int
    width: int = 128

    @nn.compact
    def __call__(self, state, time, condition, public):
        x = jnp.concatenate((state, time, jnp.sin(jnp.pi * time), condition, public), axis=-1)
        for _ in range(3):
            x = nn.elu(nn.Dense(self.width)(x))
        return nn.Dense(self.dimension, kernel_init=nn.initializers.zeros_init())(x)


def schedule(steps):
    """Integrate the singular -x/t term and diffusion by using Y=tX."""
    dt = 1.0 / steps
    start = jnp.arange(steps) * dt
    end = start + dt
    square_delta = dt * (end + start)
    cube_delta = dt * (end**2 + end * start + start**2)
    variance = (square_delta - (2.0 / 3.0) * cube_delta) / end**2
    return start, start / end, square_delta / end, jnp.sqrt(variance)


def path(velocity, control, key, shape, steps):
    """Return endpoint, pre-transition states, and exact conditional path KL.

    The transition drift is locally frozen in Y-coordinates. A control u shifts
    the Gaussian mean by sigma_discrete * sqrt(dt) * u. Training and deployment
    use this same transition law. The first FM evaluation uses x=0 to approximate
    the conditional mean drift at the Gaussian endpoint. DSRL passes velocity=None
    to use Brownian motion from zero with a standard Gaussian endpoint.
    """
    dt = 1.0 / steps
    initial = jnp.zeros(shape)
    noise = jax.random.normal(key, (steps, *shape))
    if velocity is None:
        times = jnp.arange(steps) * dt
        coefficients = times, jnp.ones_like(times), jnp.zeros_like(times), jnp.full_like(times, jnp.sqrt(dt))
    else:
        coefficients = schedule(steps)

    def advance(state, inputs):
        time, state_weight, velocity_weight, sigma, normal = inputs
        t = jnp.full_like(state[..., :1], time)
        base = state if velocity is None else state_weight * state + velocity_weight * velocity(state, t)
        u = control(state, t)
        following = base + sigma * (normal + jnp.sqrt(dt) * u)
        return following, (state, 0.5 * dt * jnp.sum(u**2, axis=-1))

    endpoint, (states, kl) = jax.lax.scan(advance, initial, (*coefficients, noise))
    return endpoint, states, kl.sum(axis=0)


def brownian_bridge(endpoint, time, key):
    """Draw one DSRL reference state per requested time conditional on the endpoint."""
    shape = jnp.broadcast_shapes(endpoint.shape, time.shape)
    noise = jax.random.normal(key, shape, endpoint.dtype)
    return time * endpoint + jnp.sqrt(time * (1.0 - time)) * noise


def matching_targets(velocity, states, terminal_gradient):
    """Discrete lean adjoint of the frozen reference transitions.

    The step-i control sees the adjoint of x_(i+1). Propagation from x_(i+1)
    to x_i differentiates only the reference mean at the sampled state.
    """
    steps = states.shape[0]
    if velocity is None:
        return jax.lax.stop_gradient(jnp.broadcast_to(-terminal_gradient, states.shape))

    def backward(adjoint, inputs):
        state, time, state_weight, velocity_weight, sigma = inputs
        t = jnp.full_like(state[..., :1], time)

        def base(x):
            return state_weight * x + velocity_weight * velocity(x, t)

        target = -jnp.sqrt(float(steps)) * sigma * adjoint
        previous = jax.vjp(base, state)[1](adjoint)[0]
        return previous, target

    _, target = jax.lax.scan(backward, terminal_gradient, (states, *schedule(steps)), reverse=True)
    return jax.lax.stop_gradient(target)
