import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import belief, learner
from icrl_bench.pipelines.controlled import design


def test_explicit_only():
    samples = jax.random.normal(jax.random.PRNGKey(3), (2, 3, 16, 32))
    z = samples.reshape(2, 3, -1)
    p = dict(belief_pool=belief.SetEncoder(32).init(jax.random.PRNGKey(1), z))
    settings = learner.Settings(2, 20, public_size=4, belief_size=32)
    def encode(x, context):
        batch = learner.Batch(x, None, None, None, None, None, None, context)
        return learner._encode(p, {}, {}, batch, None, True, settings)
    public = jnp.ones((2, 3, 4))
    x = jnp.pad(public, ((0, 0), (0, 0), (0, 5)))
    y = encode(x, z)
    np.testing.assert_allclose(y[..., 4:], samples.mean(-2), atol=1e-6)
    np.testing.assert_allclose(y, encode(x.at[..., 4:].set(77), samples[:, :, ::-1].reshape(z.shape)), atol=1e-6)


def test_balanced_pair_design():
    cfg = dict(balanced_pairs=True, eval_seed=2026121311, train_range=(.55, .88))
    order = design(cfg, 'ID', 256)[1]
    np.testing.assert_array_equal(np.sort(order, axis=-1), np.tile(np.arange(4), (256, 1)))
    for goal in range(4):
        pairs = order[order[:, 0] == goal]
        np.testing.assert_array_equal(np.bincount(pairs[:, 1] ^ goal), [0, 16, 16, 32])


def test_mixture_identical_components_and_shape():
    from icrl_bench.context.estimators.native_direct_z import MixtureHead, gaussian_nll, mixture_nll, samples
    z = jnp.ones((2, 3, 5))
    mu = jnp.zeros((2, 3, 4, 5))
    std = jnp.ones_like(mu)
    np.testing.assert_allclose(mixture_nll(z, jnp.full((2, 3, 4), -jnp.log(4.)), mu, std),
                               gaussian_nll(z, mu[..., 0, :], std[..., 0, :]), rtol=1e-5)
    params = MixtureHead(5).init(jax.random.PRNGKey(2), z)
    outputs = samples({"head": params}, "gmm", z, jnp.zeros((2, 3, 16, 5)), 1)
    assert outputs.shape == (2, 3, 16, 5) and np.isfinite(outputs).all()
    eps = jax.random.normal(jax.random.PRNGKey(3), (2, 3, 8, 5))
    noise = jnp.concatenate([eps, -eps], -2)
    def draw(residual):
        return samples({"head": params}, "gmm", z, residual, 1, mixture_key=jax.random.PRNGKey(4))
    a = draw(noise)
    b = draw(noise * 0)
    np.testing.assert_allclose(a[..., :8, :] + a[..., 8:, :], 2*b[..., :8, :], atol=1e-6)
