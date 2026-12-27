"""Discrete Boltzmann context selection with an observable entropy target.

No critic parameters and no changes to the frozen PPO-Q experiment. Scores are
not clipped. A log-temperature search keeps the logits finite; tied minima can
make an entropy target unattainable, which is explicitly reported.
"""

import jax
import jax.numpy as jnp


def entropy_boltzmann(costs, fraction):
    """Return log probabilities, entropy, and whether H=fraction*log(K) fits.

    Normalize the cost range only to condition the temperature solve. This is
    still exactly softmax(-cost/temperature), with a uniform base over candidates.
    """
    costs = jnp.asarray(costs)
    gap = costs - jnp.min(costs)
    scale = jnp.max(gap)
    unit = gap / jnp.where(scale > 0, scale, 1.0)
    k = costs.shape[-1]
    target = fraction * jnp.log(float(k))
    # At this upper inverse temperature all nonminimal probabilities are tiny.
    smallest = jnp.min(jnp.where(unit > 0, unit, 1.0))
    upper = jnp.minimum(jnp.log(100.0) - jnp.log(smallest), jnp.log(jnp.finfo(costs.dtype).max) - 2.0)

    def distribution(log_beta):
        lp = jax.nn.log_softmax(-jnp.exp(log_beta) * unit)
        return lp, -jnp.sum(jnp.exp(lp) * lp)

    def bisect(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) * 0.5
        _, h = distribution(mid)
        return jnp.where(h > target, mid, lo), jnp.where(h > target, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 48, bisect, (jnp.asarray(-30.0, costs.dtype), upper))
    lp, h = distribution((lo + hi) * 0.5)
    feasible = jnp.abs(h - target) < 2e-4
    return lp, h, feasible
