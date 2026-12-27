"""Warmstart preservation, causal replay, TD mask and gradient routing tests."""

from dataclasses import replace
from functools import wraps

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import joint
from icrl_bench.learners.scared import learner as scared
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.dark_learning import MLP


def small_model(test):
    @wraps(test)
    def execute():
        fields = ("WIDTH", "HEADS", "LAYERS", "TSTEP_WIDTH", "FF_WIDTH", "FF_DROPOUT")
        saved = [getattr(net, name) for name in fields]
        for name, value in zip(fields, (16, 2, 1, 16, 32, 0.), strict=True):
            setattr(net, name, value)
        try:
            return test()
        finally:
            for name, value in zip(fields, saved, strict=True):
                setattr(net, name, value)
    return execute


def fixture():
    rng = jax.random.PRNGKey(12)
    model = icrl.initial_model(rng, 23, 2, 8)
    settings = joint.Settings(episodes=2, reward_std=1., warmup_updates=1)
    state = joint.initial_state(model, jax.random.fold_in(rng, 1), settings)
    # Two trials, each with two complete episodes; second has right padding.
    valid = jnp.array([[1, 1, 1, 1], [1, 1, 1, 0]], bool)
    reset = jnp.array([[0, 1, 0, 1], [1, 0, 1, 0]], bool)
    terminal = reset & (jnp.cumsum(reset, 1) == 2)
    batch = joint.Batch(
        jax.random.normal(rng, (2, 5, 52)) * .1,
        jax.random.normal(jax.random.fold_in(rng, 2), (2, 5, 23)) * .1,
        jnp.ones((2, 5)), jax.random.uniform(rng, (2, 4, 2), minval=-.5, maxval=.5),
        jnp.array([[0., 1., 0., 1.], [0., 0., 1., 0.]]),
        jnp.array([[1., 2., 0., 0.], [0., 3., 4., 0.]]),
        reset, terminal, valid, jnp.array([2., 4.]))
    return model, state, settings, batch


@small_model
def test_warm_actor_import_and_export():
    model, state, settings, batch = fixture()
    context = joint.encode(state["params"], state["spectral"], state["input_norm"], batch)
    mean, std = icrl.actor(model["params"], batch.observation, batch.budget, context[..., 24:], 2)
    heads = net.actor_distribution(state["params"]["heads"], "actor", context, activation=jax.nn.elu)
    for a, b in zip(heads, (mean, std)):
        np.testing.assert_allclose(a, jnp.broadcast_to(b[..., None, :], a.shape), rtol=1e-6, atol=1e-6)
    restored = joint.deployed(state)
    for a, b in zip(jax.tree.leaves(restored["params"]["actor"]), jax.tree.leaves(model["params"]["actor"])):
        np.testing.assert_array_equal(a, b)


@small_model
def test_causal_prefix_cannot_read_future():
    _, state, _, batch = fixture()
    context = joint.encode(state["params"], state["spectral"], state["input_norm"], batch)
    altered = batch._replace(prefix=batch.prefix.at[:, 3:].add(100.))
    later = joint.encode(state["params"], state["spectral"], state["input_norm"], altered)
    np.testing.assert_allclose(context[:, :3], later[:, :3], rtol=1e-6, atol=1e-6)


@small_model
def test_pretrained_feedback_head_preserves_input_order():
    model, state, settings, batch = fixture()
    context = joint.encode(state["params"], state["spectral"], state["input_norm"], batch)[:, :-1]
    expected = MLP(2).apply(model["params"]["predictor"], jnp.concatenate(
        (batch.observation[:, :-1], batch.budget[:, :-1, None], batch.action, context[..., 24:]), axis=-1))
    actual = joint.predict_feedback(state["params"], context, batch.action, settings.observations)
    np.testing.assert_array_equal(actual, expected)


@small_model
def test_reward_crosses_inner_reset_cost_does_not():
    _, state, settings, batch = fixture()
    context = joint.encode(state["params"], state["spectral"], state["input_norm"], batch)
    legacy = joint.legacy_batch(batch, context)
    targets = dict(state["targets"])
    for name in targets:
        if "critics." in name:
            targets[name] = jnp.zeros_like(targets[name])
            if name.endswith("output_layer.bias"):
                targets[name] = jnp.ones_like(targets[name]) * (2. if "cost" in name else 1.)
    reference = dict(state, targets=targets)
    r, c = scared.td_targets(state["params"]["heads"], reference, {}, state["input_norm"], legacy,
                             jax.random.PRNGKey(5), settings.head_settings(), deterministic=True)
    np.testing.assert_allclose(r, batch.reward[..., None] * 10 + (~batch.terminal)[..., None] * net.gammas() * 10)
    np.testing.assert_allclose(c, batch.cost[..., None] * .1 + (~batch.reset)[..., None] * net.gammas() * 20,
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(legacy.features[:, 1:], batch.action)
    excess, penalty = scared.episode_excess(legacy, 2, 1.)
    assert float(excess) == 3.
    np.testing.assert_array_equal(penalty * batch.valid, [[1, 1, 0, 0], [0, 1, 1, 0]])


@small_model
def test_detached_td_features_only_block_critic_gradient():
    _, state, settings, batch = fixture()
    context = joint.encode(state["params"], state["spectral"], state["input_norm"], batch)
    legacy = joint.legacy_batch(batch, context)
    rng = jax.random.PRNGKey(17)
    targets = scared.td_targets(state["params"]["heads"], state, {}, state["input_norm"],
                                 legacy, rng, settings.head_settings(), deterministic=True)
    _, penalty = scared.episode_excess(legacy, 2, 1.)
    def critic_loss(features, detach):
        _, (_, value_loss) = scared.batch_loss(
            state["params"]["heads"], state["scorers"], {}, state["input_norm"],
            state["reward_popart"], state["cost_popart"], jnp.float32(.2),
            legacy._replace(context=features), penalty, targets, batch.valid.sum(), rng,
            settings.head_settings(), deterministic=True, detach_replay_features=detach)
        return value_loss
    live_grad = jax.grad(lambda x: critic_loss(x, False))(context)
    stopped_grad = jax.grad(lambda x: critic_loss(x, True))(context)
    assert float(jnp.linalg.norm(live_grad)) > 0.
    np.testing.assert_array_equal(stopped_grad, jnp.zeros_like(stopped_grad))


@small_model
def test_joint_gradients_and_frozen_control():
    _, state, settings, batch = fixture()
    rng = jax.random.PRNGKey(6)
    # Two updates: first uses the reference zero-step Adam warmup.
    fit = joint.make_update(settings, 1)
    live, info = fit(state, batch, rng)
    live, info = fit(live, batch, rng)
    assert float(info["encoder_grad_norm"]) > 0
    assert any(not np.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(live["params"]["encoder"]), jax.tree.leaves(state["params"]["encoder"])))
    frozen_settings = replace(settings, joint=False)
    cached = batch._replace(cached_context=joint.encode(state["params"], state["spectral"],
                                                       state["input_norm"], batch))
    frozen_fit = joint.make_update(frozen_settings, 1)
    frozen, _ = frozen_fit(state, cached, rng)
    frozen, info = frozen_fit(frozen, cached, rng)
    assert float(info["encoder_grad_norm"]) == 0.
    for name in ("encoder", "latent"):
        for a, b in zip(jax.tree.leaves(frozen["params"][name]), jax.tree.leaves(state["params"][name])):
            np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(frozen["params"]["heads"]), jax.tree.leaves(state["params"]["heads"])))


@small_model
def test_critic_warmup_preserves_policy():
    _, state, settings, batch = fixture()
    settings = replace(settings, critic_warmup_updates=2)
    fit = joint.make_update(settings, 1)
    rng = jax.random.PRNGKey(7)
    before = joint.deployed(state)
    warmed, _ = fit(state, batch, rng)
    warmed, info = fit(warmed, batch, rng)
    assert float(info["critic_only"]) == 1.
    assert float(info["encoder_grad_norm"]) == 0.
    after = joint.deployed(warmed)
    for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(
        jax.tree.leaves(state["params"]["heads"]), jax.tree.leaves(warmed["params"]["heads"])))
    _, info = fit(warmed, batch, rng)
    assert float(info["critic_only"]) == 0.
    assert float(info["encoder_grad_norm"]) > 0.
    assert float(info["policy_learning_rate"]) == 0.

