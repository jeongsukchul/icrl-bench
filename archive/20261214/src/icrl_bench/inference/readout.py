"""Read decoded Teacher codes of shape [batch, particles, latent_dim].

Callers own PRNG splitting, candidate generation, scoring and refresh timing.
"""

import jax
import jax.numpy as jnp

from icrl_bench.inference.spec import LatentSpec


def standardized_readout(candidates, key, mode, stats):
    """Return a standardized point estimate for the latent ablation actor."""
    n, particles, _ = candidates.shape
    if mode == "mean":
        chosen = candidates.mean(axis=1)
    elif mode == "sample":
        choice = jax.random.randint(key, (n,), 0, particles)
        chosen = candidates[jnp.arange(n), choice]
    else:
        raise ValueError(f"Unknown readout {mode!r}")
    return (chosen - stats["z_mean"]) / stats["z_std"]


def sample_world(candidates, key, *, teacher_cost=None, temperature=None):
    """Sample an unstandardized code and return effective sample size per lane.

    Positive temperature favors higher Teacher V_cost world hypotheses.
    This score does not measure Student action risk or observation likelihood.
    Omitting both arguments gives uniform categorical sampling.
    """
    shape = candidates.shape[:2]
    if teacher_cost is None and temperature is None:
        logits = jnp.zeros(shape, dtype=candidates.dtype)
    elif teacher_cost is None or temperature is None or teacher_cost.shape != shape:
        raise ValueError("Expected a temperature and one Teacher cost per candidate")
    else:
        logits = (teacher_cost - teacher_cost.max(-1, keepdims=True)) / temperature
    probability = jax.nn.softmax(logits)
    choice = jax.random.categorical(key, logits)
    chosen = candidates[jnp.arange(shape[0]), choice]
    return chosen, 1.0 / jnp.square(probability).sum(-1)


def read_candidates(candidates, spec: LatentSpec, selection_key, *, teacher_cost=None):
    """Reduce [B,N,D] in decoded latent coordinates. Set pooling stays inside the learner."""
    if candidates.ndim != 3 or candidates.shape[1] != spec.particles:
        raise ValueError("Expected [batch, particles, dim] matching the latent spec")
    if (spec.readout == "tilt") != (teacher_cost is not None):
        raise ValueError("Only tilt requires a score for every candidate")
    n = candidates.shape[0]
    if spec.readout == "point":
        return candidates[:, 0], jnp.ones(n)
    if spec.readout == "mean":
        return candidates.mean(1), jnp.full(n, spec.particles, dtype=jnp.float32)
    if spec.readout == "set":
        return candidates, jnp.full(n, spec.particles, dtype=jnp.float32)
    return sample_world(candidates, selection_key, teacher_cost=teacher_cost, temperature=spec.temperature)
