import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.imitation.xland_posterior import METHODS, History, init, loss, predictor


def test_prefix_and_padding_invariance():
    key = jax.random.PRNGKey(832)
    x = jax.random.normal(key, (2, 6, 20))
    valid = jnp.array([[1, 0, 1, 1, 1, 1]] * 2, bool)
    p = History().init(key, x, valid)

    def enc(a):
        return History().apply(p, a, valid)

    np.testing.assert_allclose(enc(x)[:, 2], enc(x.at[:, 3:].set(110.0).at[:, 1].set(-42.0))[:, 2], atol=1e-6)
    assert not np.allclose(enc(x)[:, 2], enc(x.at[:, 0].set(0))[:, 2])


def test_same_initialization_and_finite_heads():
    key = jax.random.PRNGKey(42)
    x = jax.random.normal(key, (2, 6, 20))
    valid = jnp.ones((2, 6), bool)
    target = jax.random.normal(key, (2, 64))
    for method in METHODS:
        params = init(key, method, x, valid)
        if method == "det":
            reference = params[0]
        for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(params[0])):
            np.testing.assert_array_equal(a, b)
        value, grad = jax.value_and_grad(loss)(params, method, x, valid, target, key)
        assert np.isfinite(value) and all(np.isfinite(a).all() for a in jax.tree.leaves(grad))
        assert np.linalg.norm(grad[0]["params"]["position"]) > 0
        z = predictor(method)((params, 0.0, 1.0), x[0], valid[0], 2, key)
        assert z.shape == (64,) and jnp.all(jnp.abs(z) <= 1)
