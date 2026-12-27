"""Regression checks for the two different FM actor input contracts."""

from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.inference.readout import sample_world, standardized_readout


def test_module_identity():
    for old, new in (
        ("safe_racing.scared_model", "learners.scared.model"),
        ("safe_racing.native_direct_z", "context.estimators.native_direct_z"),
        ("safe_racing.velocity_trial", "envs.crax.velocity_trial"),
        ("crax_episode_metrics", "evaluation.episode_metrics"),
        ("crax_multitask_posterior", "pipelines.crax_posterior"),
    ):
        assert import_module(old) is import_module("icrl_bench." + new)


def test_seeded_readouts_match_inline_collector():
    n, particles, dim = 8, 16, 3
    key = jax.random.PRNGKey(42)
    candidates = jnp.arange(n * particles * dim, dtype=jnp.float32).reshape(n, particles, dim)
    stats = dict(z_mean=jnp.array([4.0, 3.0, 2.0]), z_std=jnp.array([2.0, 1.0, 0.5]))
    indices = jax.random.randint(key, (n,), 0, particles)
    for mode, expected in (("sample", candidates[jnp.arange(n), indices]), ("mean", candidates.mean(1))):
        actual = standardized_readout(candidates, key, mode, stats)
        np.testing.assert_array_equal(actual, (expected - stats["z_mean"]) / stats["z_std"])
    for tau in (None, 0.4, 0.2):
        cost = None if tau is None else candidates[..., 0] / 32
        logits = jnp.zeros((n, particles)) if tau is None else (cost - cost.max(-1, keepdims=True)) / tau
        expected = candidates[jnp.arange(n), jax.random.categorical(key, logits)]
        chosen, ess = sample_world(candidates, key, teacher_cost=cost, temperature=tau)
        np.testing.assert_array_equal(chosen, expected)
        np.testing.assert_allclose(ess, 1 / (jax.nn.softmax(logits) ** 2).sum(-1))


def test_point_control_receives_matched_public_evidence():
    from icrl_bench.context.estimators.posterior import condition

    h = jnp.ones((2, 4))
    evidence = jnp.zeros((2, 3))
    for method in ("rma_event", "gaussian", "fm"):
        np.testing.assert_array_equal(condition(method, h, evidence), jnp.concatenate((h, evidence), -1))
    np.testing.assert_array_equal(condition("rma", h, evidence), h)
