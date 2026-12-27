import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context import native_latent_teacher as teacher


def synthetic(settings):
    key = jax.random.PRNGKey(9)
    params = teacher.initialize(key, settings)
    T, B = 5, 2
    p = jax.random.normal(jax.random.fold_in(key, 1), (T, B, teacher.PUBLIC_SIZE))
    c = jax.random.normal(jax.random.fold_in(key, 2), (T, B, teacher.CONTEXT_SIZE))
    action, raw, lp, mean, logstd, vr, vc = teacher.make_actor(settings)(params, p, c, key)
    valid = jnp.array([[1, 1], [1, 1], [1, 1], [1, 0], [0, 0]], bool)
    ended = jnp.array([[0, 0], [1, 0], [0, 1], [1, 0], [0, 0]], bool)
    reward = jnp.where(valid, 1., 0.)
    return params, teacher.Rollout(p, c, raw, lp, mean, logstd, vr, vc, reward, reward * .1, valid, ended)


def test_shared_context_and_ppo_parity():
    settings = teacher.Settings(width=16, latent_dim=8)
    params, b = synthetic(settings)
    z = teacher.encode_context(params, b.context, settings)
    m, ls = teacher.action_from_code(params, b.public, z, settings)
    r, c = teacher.values_from_code(params, b.public, z, settings)
    actual = teacher.forward(params, b.public, b.context, settings)
    np.testing.assert_allclose(actual[0], m)
    np.testing.assert_allclose(actual[1], jnp.broadcast_to(ls, m.shape))
    np.testing.assert_allclose(actual[2], r)
    np.testing.assert_allclose(actual[3], c)
    kl, lp = map(float, teacher.make_policy_audit(settings)(params, b))
    assert abs(kl) < 1e-6 and lp < 1e-5
    target = teacher.make_targets(settings)(b)
    opt = teacher.make_optimizer(settings)
    state = opt.init(params)
    flat = lambda x: x.reshape((-1, *x.shape[2:]))
    idx = np.flatnonzero(np.asarray(b.valid).ravel()).astype(np.int32)
    # Fixed-size batches including one dummy/masked sample, then empty batch.
    indices = np.zeros((3, 4), np.int32)
    masks = np.zeros_like(indices, bool)
    indices.ravel()[:len(idx)] = idx
    masks.ravel()[:len(idx)] = True
    run = teacher.make_epoch(settings, opt)
    new, newstate, info = run(params, state, jax.tree.map(flat, b), jax.tree.map(flat, target),
                              indices, masks, jnp.float32(.2))
    assert np.isfinite(np.asarray(info)).all()
    diff = sum(float(jnp.sum(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(params["encoder"]),
                                                             jax.tree.leaves(new["encoder"])))
    assert diff > 0.
    # An entirely empty padded minibatch does not advance Adam.
    same, samestate, info = run(new, newstate, jax.tree.map(flat, b), jax.tree.map(flat, target),
                                  indices, np.zeros_like(masks), jnp.float32(.2))
    for a, b in zip(jax.tree.leaves((new, newstate)), jax.tree.leaves((same, samestate))):
        np.testing.assert_array_equal(a, b)


def test_terminal_and_padding_targets():
    settings = teacher.Settings(width=8, gamma=1., gae_lambda=1., cost_gae_lambda=1.)
    _, b = synthetic(settings)
    # Two episodes in lane0, one in lane1; padding may not enter any target.
    b = b._replace(reward_value=jnp.zeros_like(b.reward_value), cost_value=jnp.zeros_like(b.cost_value),
                   reward=jnp.where(b.valid, 1., 1000.), cost=jnp.where(b.valid, 2., 1000.))
    t = teacher.make_targets(settings)(b)
    expected = np.array([[2, 3], [1, 2], [2, 1], [1, 0], [0, 0]], np.float32)
    np.testing.assert_allclose(t.reward_target, expected, atol=1e-6)
    np.testing.assert_allclose(t.cost_target, expected * 2., atol=1e-6)


def test_context_modes_and_public_scaling():
    p = jnp.ones((3, teacher.OBSERVATION_SIZE))
    b = jnp.array([10., 20., 30.])
    o = teacher.public_features(p, b-2., b, jnp.array([0., .2, .5]))
    assert o.shape == (3, teacher.PUBLIC_SIZE)
    np.testing.assert_allclose(o[..., -3], (b-2.)/50.)
    np.testing.assert_allclose(o[..., -1], [0., .2, .5])
    for mode, size in (("latent", 8), ("raw", 20), ("blind", 0)):
        settings = teacher.Settings(context_mode=mode, width=8, latent_dim=8)
        params = teacher.initialize(jax.random.PRNGKey(2), settings)
        c = jnp.ones((3, teacher.CONTEXT_SIZE))
        z = teacher.encode_context(params, c, settings)
        assert z.shape == (3, size)
        if mode == "raw":
            np.testing.assert_array_equal(z, c)
        if mode != "latent":
            assert "encoder" not in params
        assert teacher.forward(params, o, c, settings)[0].shape == (3, 2)
