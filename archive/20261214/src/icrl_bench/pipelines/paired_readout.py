"""Frozen DarkPoint posteriors. The Student never receives the true layout."""

import jax
import jax.numpy as jnp

from icrl_bench.context.estimators.native_direct_z import decode, samples
from icrl_bench.context.estimators.posterior import sampler_method
from icrl_bench.inference.readout import read_candidates
from icrl_bench.inference.spec import LatentSpec


def make_posterior(estimator, *, particles, nfe, noise_seed, dim):
    """Generate [B,N,D] decoded Teacher codes, independently of the policy readout."""
    method = sampler_method(estimator)
    if particles < 2 or particles % 2 or nfe < 1 or dim < 1:
        raise ValueError("Expected positive dimensions, NFE and antithetic pairs")
    half = jax.random.normal(jax.random.PRNGKey(noise_seed), (particles // 2, dim))
    base = jnp.concatenate([half, -half])

    def draw(model, condition, proposal_key):
        noise = jnp.broadcast_to(base, (condition.shape[0], particles, dim))
        kwargs = {"mixture_key": proposal_key} if method == "gmm" else {}
        raw = samples(model["params"], method, condition, noise, nfe, **kwargs)
        return decode(raw, model["stats"])[0]

    return draw


def make_sampler(arm, *, particles, nfe, noise_seed, dim, cost_fn=None):
    """Adapt a posterior and readout to the collector's existing replay representation."""
    spec = LatentSpec.darkpoint(arm, particles)
    if (spec.readout == "tilt") != (cost_fn is not None):
        raise ValueError("Only a tilted readout uses Teacher cost")
    draw = make_posterior(spec.estimator, particles=particles, nfe=nfe, noise_seed=noise_seed, dim=dim)

    def sample(model, condition, public, proposal_key, selection_key):
        codes = draw(model, condition, proposal_key)
        cost = cost_fn(public, codes) if cost_fn is not None else None
        chosen, ess = read_candidates(codes, spec, selection_key, teacher_cost=cost)
        stats = model["stats"]
        stored = (chosen - stats["z_mean"]) / stats["z_std"]
        if spec.readout == "set":
            stored = stored.reshape(condition.shape[0], -1)
        return stored, ess, None

    return sample
