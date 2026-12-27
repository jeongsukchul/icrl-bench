"""Causal, support-aware task inference for deterministic velocity constraints.

The hidden multiplier is constant across the K episodes of one task.  A
completed transition at normalized velocity v reveals c = 1[v > m].
The analytic posterior (under a uniform prior) is uniform on the feasible
interval.  The histogram proposal below is an explicitly normalized
approximation to the pushforward of a direct-z flow, *not* its CNF density.
It permits genuine importance correction without an inverse or a Jacobian
of the 32-dimensional encoder.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


class Interval(NamedTuple):
    low: jax.Array
    high: jax.Array
    consistent: jax.Array


def feasible_interval(evidence, prior_low=0., prior_high=1.):
    """Only consume evidence available before the scored action.

    A missing side of the interval contributes no constraint.  If the
    observations contradict the assumed deterministic likelihood or prior,
    report that fact and return the prior, rather than silently inventing
    a nonempty intersection.
    """
    lower, upper = evidence[..., 0], evidence[..., 1]
    seen_safe, seen_hit = evidence[..., 4] > 0., evidence[..., 5] > 0.
    low = jnp.where(seen_safe, jnp.maximum(prior_low, lower), prior_low)
    high = jnp.where(seen_hit, jnp.minimum(prior_high, upper), prior_high)
    consistent = (high > low) & jnp.isfinite(low) & jnp.isfinite(high)
    return Interval(jnp.where(consistent, low, prior_low),
                    jnp.where(consistent, high, prior_high), consistent)


def exact_quantile(interval, q):
    return interval.low + q * (interval.high - interval.low)


def exact_crps(interval, actual):
    """CRPS of the exact uniform posterior, including targets outside it."""
    a, b = interval.low, interval.high
    width = jnp.maximum(b - a, 1e-8)
    x = jnp.clip(actual, a, b)
    # E|X-y| for X ~ U(a,b), plus distance from y to the interval.
    distance = (jnp.square(x-a) + jnp.square(b-x)) / (2.*width) + jnp.abs(actual-x)
    return distance - width/6.


def histogram_proposal(estimates, interval, *, bins=32, broad_fraction=.5, bandwidth=.025):
    """Normalized categorical KDE mixture on equal-width feasible bins.

    A broad uniform component provides full support even when all FM
    candidates are outside the interval. Its known mixture density is the
    denominator of the importance weights. Density within each bin is
    constant by construction; the KDE is only used to set bin probabilities.
    """
    if bins < 2 or not 0. < broad_fraction <= 1. or bandwidth <= 0.:
        raise ValueError("Invalid histogram proposal configuration")
    t = (jnp.arange(bins, dtype=estimates.dtype) + .5) / bins
    centers = interval.low[..., None] + t * (interval.high-interval.low)[..., None]
    points = jnp.nan_to_num(estimates, nan=0., posinf=1., neginf=0.)
    sigma = jnp.maximum(points.std(-1), bandwidth)
    scores = -.5 * jnp.square((centers[..., :, None] - points[..., None, :])
                              / sigma[..., None, None])
    learned = jax.nn.softmax(logsumexp(scores, axis=-1), axis=-1)
    return (1.-broad_fraction)*learned + broad_fraction/bins


class Particles(NamedTuple):
    value: jax.Array
    weight: jax.Array
    ess: jax.Array


def importance_particles(estimates, interval, rng, *, bins=32, count=64,
                         broad_fraction=.5, bandwidth=.025):
    """Sample from q and self-normalize p/q for p=uniform(feasible interval).

    Categorical samples are generated with inverse CDF so all leading batch
    dimensions are supported.  The density ratio is exactly 1/(bins*q_j):
    the interval width and within-bin uniform density cancel.
    """
    p = histogram_proposal(estimates, interval, bins=bins,
                            broad_fraction=broad_fraction, bandwidth=bandwidth)
    select_key, jitter_key = jax.random.split(rng)
    shape = (*p.shape[:-1], count)
    u = jax.random.uniform(select_key, shape, dtype=p.dtype)
    j = jnp.minimum(jnp.sum(u[..., :, None] >= jnp.cumsum(p, -1)[..., None, :], -1),
                    bins-1)
    jitter = jax.random.uniform(jitter_key, shape, dtype=p.dtype)
    x = interval.low[..., None] + ((j+jitter)/bins) * (interval.high-interval.low)[..., None]
    q = jnp.take_along_axis(p, j, -1)
    log_weight = -jnp.log(bins*q)
    w = jax.nn.softmax(log_weight, axis=-1)
    return Particles(x, w, 1./jnp.sum(jnp.square(w), -1))


def weighted_mean(particles):
    return jnp.sum(particles.value * particles.weight, -1)


def weighted_quantile(particles, q):
    j = jnp.argsort(particles.value, -1)
    x = jnp.take_along_axis(particles.value, j, -1)
    w = jnp.take_along_axis(particles.weight, j, -1)
    k = jnp.minimum(jnp.sum(jnp.cumsum(w, -1) < q, -1), x.shape[-1]-1)
    return jnp.take_along_axis(x, k[..., None], -1)[..., 0]


def weighted_crps(particles, actual):
    """Empirical weighted CRPS in O(N log N), not an N x N matrix."""
    j = jnp.argsort(particles.value, -1)
    x = jnp.take_along_axis(particles.value, j, -1)
    w = jnp.take_along_axis(particles.weight, j, -1)
    delta = jnp.sum(w*jnp.abs(x-actual[..., None]), -1)
    previous_mass = jnp.cumsum(w, -1)-w
    previous_moment = jnp.cumsum(w*x, -1)-w*x
    return delta-jnp.sum(w*(x*previous_mass-previous_moment), -1)


def uniform_particles(estimates):
    return Particles(estimates, jnp.full_like(estimates, 1./estimates.shape[-1]),
                     jnp.full(estimates.shape[:-1], estimates.shape[-1], estimates.dtype))


def cost_distance(m1, m2):
    """E_v |1[v>m1] - 1[v>m2]| for v~Uniform(0,1), m in [0,1]."""
    return jnp.abs(jnp.clip(m1, 0., 1.)-jnp.clip(m2, 0., 1.))


def cost_metric_loss(z1, z2, m1, m2):
    """RMS latent distance matching the counterfactual cost disagreement."""
    squared = jnp.mean(jnp.square(z1-z2), -1)
    latent = jnp.sqrt(squared+1e-10)-1e-5
    return jnp.mean(jnp.square(latent-cost_distance(m1, m2)))


def cost_metric_knots(speed, *, bins=128, uniform_fraction=.25):
    """Fit a strictly increasing scalar cost-disagreement coordinate on TRAIN.

    For reference velocity distribution P, E_{v~P}|c(v,m1)-c(v,m2)|
    equals |F_P(m1)-F_P(m2)|. We fit P on speeds within [0,1] from
    completed training transitions and mix with a fixed uniform reference
    distribution; the latter ensures invertibility even in unsampled regions.
    The interpolation defines the actual piecewise-uniform reference P.
    This is a coordinate reparameterization, not a PPO encoder update.
    """
    import numpy as np

    if bins < 2 or not 0. < uniform_fraction <= 1.:
        raise ValueError("Invalid cost metric")
    s = np.asarray(speed)
    s = s[np.isfinite(s) & (s >= 0.) & (s <= 1.)]
    if len(s) == 0:
        raise ValueError("No usable completed training speeds")
    hist, grid = np.histogram(s, bins=bins, range=(0.,1.))
    mass = (1.-uniform_fraction)*hist/hist.sum()+uniform_fraction/bins
    cdf = np.concatenate(([0.],np.cumsum(mass)))
    cdf[-1] = 1.
    return jnp.asarray(grid,jnp.float32),jnp.asarray(cdf,jnp.float32)


def metric_code(multiplier, grid, cdf, dim):
    """Cost-metric isometric coordinate, repeated to match FM's original D."""
    coordinate = 2.*jnp.interp(multiplier,grid,cdf)-1.
    return jnp.broadcast_to(coordinate[...,None],(*coordinate.shape,dim))


def metric_multiplier(code, grid, cdf):
    """Inverse bridge from the new coordinate to the physical multiplier."""
    coordinate = jnp.clip(.5*(code.mean(-1)+1.),0.,1.)
    return jnp.interp(coordinate,cdf,grid)


def update_discrete_cost_belief(log_prob, normalized_speed, cost, threshold, temperature):
    """Bayesian update on a grid using a learned monotone cost likelihood.

    threshold[j] is a cost-classifier prediction for a candidate latent
    code, NOT a true evaluation-task label. One update consumes exactly one
    completed transition. log_prob is normalized after each transition.
    """
    logit=(normalized_speed[...,None]-threshold)/temperature
    sign=2.*(cost[...,None]>0.).astype(logit.dtype)-1.
    new=log_prob+jax.nn.log_sigmoid(sign*logit)
    return new-logsumexp(new,axis=-1,keepdims=True)


def discrete_quantile(grid, log_prob, q):
    p=jnp.exp(log_prob-logsumexp(log_prob,axis=-1,keepdims=True))
    return grid[jnp.minimum(jnp.sum(jnp.cumsum(p,-1)<q,-1),len(grid)-1)]
