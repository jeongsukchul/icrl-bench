import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.ppo.xland import logp
from icrl_bench.learners.ppo.xland_joint import ACTOR, ARMS, code, init


def test_gae_reset_and_padding():
    from train_xland_joint import gae

    r = jnp.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    a = gae(r, jnp.zeros_like(r), r > 0, jnp.array([True, False]), jnp.array([5.0, 5.0]))
    np.testing.assert_allclose(a[0], [1.0, 5.95])
    assert (a[1:] == 0).all()


def test_actor_gradient_and_replay():
    keys = jax.random.split(jax.random.PRNGKey(2026), 2)
    token = jax.random.normal(keys[0], (2, 60, 540))
    mask = jnp.arange(60)[None, :] <= jnp.array([0, 2])[:, None]
    index = jnp.array([0, 2])
    obs = jnp.full((2, 5, 5, 2), 3, jnp.uint8)
    goal = jnp.ones((2, 5), jnp.uint8)
    for arm in ARMS:
        p = init(42, arm)
        _, z, c, w = code(p, arm, token, mask, index, keys)

        def obj(params):
            _, new, _, weight = code(params, arm, token, mask, index, keys, c)
            logits, _ = ACTOR.apply(params["actor"], obs, new, goal)
            return (logp(logits, jnp.array([1, 3])) + weight).sum(), (new, weight)

        (_, (new, weight)), g = jax.value_and_grad(obj, has_aux=True)(p)
        np.testing.assert_allclose(new, z, atol=1e-6)
        np.testing.assert_allclose(weight, w, atol=1e-6)
        for group in ["history", "actor"] + (["head"] if "head" in p else []):
            norm = sum(float(jnp.sum(v * v)) for v in jax.tree.leaves(g[group]))
            assert norm > 0 and np.isfinite(norm)


def test_skip_controls():
    from icrl_bench.learners.ppo.xland_joint import SKIP_ARMS, readout

    h = jnp.full((2, 64), 0.1)
    z = jnp.full_like(h, 0.5)
    keys = jax.random.split(jax.random.PRNGKey(3))
    p = init(42, "fm_skip")
    for arm in SKIP_ARMS:
        other = init(42, arm)
        for left, right in zip(jax.tree.leaves(p), jax.tree.leaves(other), strict=True):
            np.testing.assert_array_equal(left, right)
        x = readout(arm, h, z, keys)
        assert x.shape == (2, 128)
        np.testing.assert_allclose(x[:, :64], jnp.tanh(h))
        assert bool(jnp.all(x[:, 64:] == z)) == (arm != "noise_skip")
        g = jax.grad(lambda y: readout(arm, h, y, keys).sum())(z)
        assert bool(jnp.any(g)) == (arm == "fm_skip")
    np.testing.assert_array_equal(readout("fm", h, z, keys), z)


def test_action_probability_mixture():
    from xland_trials import marginal_logits

    scores = jnp.array([[7.0, 0.0], [0.0, 0.1]])
    actual = jnp.exp(marginal_logits(scores))
    np.testing.assert_allclose(actual, jax.nn.softmax(scores).mean(0), atol=1e-6)
    assert not jnp.allclose(actual, jax.nn.softmax(scores.mean(0)))
