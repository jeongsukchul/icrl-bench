"""MMD and LeWM-style SIGReg statistics (source attribution in NOTICE)."""

import math
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np


def bounded_gaussian_prior(key, count, dimension, std=0.35):
    """Independent N(0,std²) coordinates conditioned to lie in (-1,1)."""
    return std * jax.random.truncated_normal(key, lower=-1.0 / std, upper=1.0 / std, shape=(count, dimension))


def imq_mmd_squared(x, y, prior_std=0.35):
    """Unbiased two-sample, five-scale IMQ MMD²; negative estimates retained.

    x and y must be independent iid probe sets. Their sizes need not match.
    The diagonal terms are excluded from the within-sample expectations.
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("MMD requires two matrices with the same feature dimension")
    n, m = x.shape[0], y.shape[0]
    if min(n, m) < 2:
        raise ValueError("Unbiased MMD requires at least two samples per set")

    def kernel(a, b):
        distances = jnp.maximum(jnp.sum(a * a, -1)[:, None] + jnp.sum(b * b, -1)[None, :] - 2 * a @ b.T, 0.0)
        constants = 2 * x.shape[1] * prior_std**2 * jnp.asarray((0.2, 0.5, 1.0, 2.0, 5.0), dtype=x.dtype)
        return jnp.mean(constants[:, None, None] / (constants[:, None, None] + distances[None, :, :]), axis=0)

    xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
    return (
        (jnp.sum(xx) - jnp.trace(xx)) / (n * (n - 1))
        + (jnp.sum(yy) - jnp.trace(yy)) / (m * (m - 1))
        - 2 * jnp.mean(xy)
    )


def sigreg_statistic(context, key, *, num_projections=1024, knots=17, directions=None):
    """LeWM's B-scaled statistic for (B,D) or (T,B,D) embeddings.

    Directions are fresh random unit columns unless supplied for numerical
    parity tests. Time indices are separate batches, as in the upstream
    implementation. No centering/standardization may hide variance collapse.
    The finite quadrature uses [0,3] and its symmetric negative frequencies.
    """
    if context.ndim not in (2, 3) or context.shape[-2] < 2 or context.shape[-1] < 1:
        raise ValueError("Expected (B,D) or (T,B,D), with B>=2 and D>=1")
    if not isinstance(num_projections, int) or num_projections < 1:
        raise ValueError("num_projections must be a positive integer")
    if not isinstance(knots, int) or knots < 2:
        raise ValueError("knots must be an integer >=2")
    context = jnp.asarray(context, dtype=jnp.float32)
    if directions is None:
        directions = jax.random.normal(key, (context.shape[-1], num_projections))
        directions /= jnp.maximum(jnp.linalg.norm(directions, axis=0), 1e-12)
    elif directions.shape != (context.shape[-1], num_projections):
        raise ValueError("Supplied unit directions have the wrong shape")
    directions = jnp.asarray(directions, dtype=jnp.float32)
    t = jnp.linspace(0.0, 3.0, knots, dtype=jnp.float32)
    dt = 3.0 / (knots - 1)
    weights = jnp.full((knots,), 2.0 * dt).at[0].set(dt).at[-1].set(dt)
    phi = jnp.exp(-t * t / 2.0)
    phase = (context @ directions)[..., None] * t
    error = (jnp.mean(jnp.cos(phase), axis=-3) - phi) ** 2
    error += jnp.mean(jnp.sin(phase), axis=-3) ** 2
    return jnp.mean((error @ (weights * phi)) * context.shape[-2])


@lru_cache(maxsize=16)
def reference_coefficients(prior_std=0.35, bound=1.0, degree=24):
    """Chebyshev approximation of the standardized1D CF on frequencies[-3,3].

    Parameters are compile-time constants. Gauss-Legendre quadrature computes
    the normalized truncated Gaussian integral; independent scipy.quad tests
    establish the approximation accuracy. No simulation or learned moments.
    """
    if not math.isfinite(prior_std) or not math.isfinite(bound) or prior_std <= 0 or bound <= 0:
        raise ValueError("Positive finite Gaussian scale and physical bound required")
    truncation = bound / prior_std
    if not 0.25 <= truncation <= 8.0 or degree < 16:
        raise ValueError("Validated truncation ratio[.25,8] and polynomial degree>=16 required")
    nodes, weights = np.polynomial.legendre.leggauss(128)
    x = nodes * truncation
    weights = weights * truncation * np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    weights /= math.erf(truncation / math.sqrt(2))
    # Oversample Chebyshev nodes; symmetry makes imaginary part exactly zero.
    nodes_count = 4 * (degree + 1)
    cheb = np.cos(np.pi * (np.arange(nodes_count) + 0.5) / nodes_count)
    y = np.cos(3 * cheb[:, None] * x[None, :]) @ weights
    coefficients = np.polynomial.chebyshev.chebfit(cheb, y, degree)
    coefficients[1::2] = 0.0
    return tuple(float(v) for v in coefficients)


def characteristic_1d(frequency, coefficients):
    """Clenshaw evaluation; frequencies in[-3,3] as in the SIGReg quadrature."""
    z = jnp.asarray(frequency, jnp.float32) / 3
    c = jnp.asarray(coefficients, jnp.float32)

    def step(i, carry):
        b1, b2 = carry
        value = c[c.shape[0] - 1 - i] + 2 * z * b1 - b2
        return value, b1

    b1, b2 = jax.lax.fori_loop(0, c.shape[0] - 1, step, (jnp.zeros_like(z), jnp.zeros_like(z)))
    return c[0] + z * b1 - b2


def reference_cf(directions, knots, coefficients):
    # Each coordinate is an independent truncated Normal. A projection is not
    # itself a truncated Normal; its CF is the PRODUCT of coordinate CFs.
    individual = characteristic_1d(directions[..., None] * knots, coefficients)
    return jnp.prod(individual, axis=0)


def bounded_sigreg_statistic(
    context, key, *, prior_std=0.35, bound=1.0, projections=1024, knots=17, directions=None
):
    if context.ndim != 2 or context.shape[0] < 2:
        raise ValueError("Expected[B,D],B>=2")
    if projections < 1 or knots < 2:
        raise ValueError("Positive projection count, at least2 knots")
    if directions is None:
        directions = jax.random.normal(key, (context.shape[-1], projections))
        directions /= jnp.maximum(jnp.linalg.norm(directions, axis=0), 1e-12)
    if directions.shape != (context.shape[-1], projections):
        raise ValueError("Wrong projection shape")
    t = jnp.linspace(0.0, 3.0, knots)
    target = reference_cf(directions, t, reference_coefficients(prior_std, bound))
    phase = (context / prior_std @ directions)[..., None] * t
    error = (jnp.mean(jnp.cos(phase), axis=0) - target) ** 2 + jnp.mean(jnp.sin(phase), axis=0) ** 2
    dt = 3 / (knots - 1)
    weight = jnp.full((knots,), 2 * dt).at[0].set(dt).at[-1].set(dt)
    # Original Gaussian frequency weighting; referenceCF itself is truncated.
    return jnp.mean(error @ (weight * jnp.exp(-t * t / 2))) * context.shape[0]
