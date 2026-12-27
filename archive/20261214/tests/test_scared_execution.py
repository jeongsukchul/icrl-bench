"""Execution-only SCARED changes must preserve the training problem."""
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared import model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_crax_jax_scared import Replay


def test_scared_head_width_preserves_the_history_encoder():
    with patch.multiple(model, WIDTH=16, HEADS=2, LAYERS=1, TSTEP_WIDTH=16, FF_WIDTH=32):
        key = jax.random.PRNGKey(12)
        narrow = learner.initial_state(key, 5, 2, context_size=3, head_width=16)
        wide = learner.initial_state(key, 5, 2, context_size=3, head_width=32)
        for name, value in narrow["params"].items():
            if name.startswith(("tstep_encoder.", "traj_encoder.")):
                np.testing.assert_array_equal(value, wide["params"][name])
        features = jnp.zeros((1, 2, 19))
        actions = jnp.zeros((1, 2, len(model.GAMMAS), 2))
        for state, width in ((narrow, 16), (wide, 32)):
            params = state["params"]
            assert params["actor.base.in_layer.weight"].shape == (width, 19)
            mean, _ = model.actor_distribution(params, "actor", features, primary=True)
            assert mean.shape == (1, 2, 2)
            for critic in ("critics", "cost_critics"):
                assert params[f"{critic}.net.inp_layer.weight"].shape == (model.CRITICS, 22, width)
                assert model.critic(params, critic, features, actions).shape == (1, 2, model.CRITICS, len(model.GAMMAS))


def test_causal_attention_block256_matches_original():
    q, k, v = (jax.random.normal(key, (1, 521, 2, 8))
               for key in jax.random.split(jax.random.PRNGKey(3), 3))

    def objective(backend):
        def value(q, k, v):
            return jnp.square(model._self_attention(q, k, v, backend)).sum()
        return jax.value_and_grad(value, argnums=(0, 1, 2))(q, k, v)

    old = model._self_attention(q, k, v, "xla_block")
    fast = model._self_attention(q, k, v, "xla_block256")
    np.testing.assert_allclose(old, fast, rtol=2e-5, atol=3e-6)
    for a, b in zip(jax.tree.leaves(objective("xla_block")),
                    jax.tree.leaves(objective("xla_block256")), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=6e-6)


def test_replay_count_matches_sampled_frames_after_wrap_and_restore():
    replay = Replay(4, (7, 12), 2)
    frames = np.zeros((8, 7, 12), np.float32)
    frames[:, 3, -4] = frames[:, 6, -4] = 1
    frames[:, :, 0] = np.arange(8)[:, None]
    for i in range(8):
        frames[i, 1:1+i % 6 + 1, -2] = 1
    budgets = np.arange(8, dtype=np.float32)
    replay.extend(frames[:5], budgets[:5])
    replay.extend(frames[5:], budgets[5:])
    # The same restore offset used by read_checkpoint replays the surviving
    # whole chunks into the same ring slots.
    restored = Replay(4, (7, 12), 2)
    restored.count = 3
    restored.extend(frames[3:], budgets[3:])
    for seed in range(5):
        key = jax.random.PRNGKey(seed)
        old = replay.sample(key, 32)
        sample = replay.sample(key, 32, with_transition_count=True)
        np.testing.assert_array_equal(sample[0], old[0])
        np.testing.assert_array_equal(sample[1], old[1])
        assert sample[2] == int(np.asarray(old[0][:, 1:, -2]).sum())
        again = restored.sample(key, 32, with_transition_count=True)
        np.testing.assert_array_equal(again[0], sample[0])
        np.testing.assert_array_equal(again[1], sample[1])
        assert again[2] == sample[2]


def test_matmul_precision_scoped_to_learner_trace():
    observed = []
    settings = learner.Settings(1, 1)
    frames = jnp.zeros((1, 2, 10), dtype=jnp.float32)
    budgets = jnp.ones(1)

    def stub(state, batch, key, settings, microbatch, **kwargs):
        observed.append(jax.config.jax_default_matmul_precision)
        return state, batch.valid.sum()

    with jax.default_matmul_precision("highest"):
        with patch.object(learner, "learner_step", stub):
            update = learner.make_update(settings, 1, matmul_precision="tensorfloat32")
            update(jnp.zeros(1), frames, budgets, jax.random.PRNGKey(0))
        assert observed == ["tensorfloat32"]
        assert jax.config.jax_default_matmul_precision == "highest"


def test_shared_full_batch_encoding_preserves_one_step_with_dropout():
    """Both target and online losses must use the same history and RNG."""
    original = (model.WIDTH, model.HEADS, model.LAYERS, model.TSTEP_WIDTH, model.FF_WIDTH)
    try:
        model.WIDTH, model.HEADS, model.LAYERS = 16, 4, 1
        model.TSTEP_WIDTH, model.FF_WIDTH = 16, 32
        key = jax.random.PRNGKey(19)
        batch_size, length, input_size = 4, 4, 12
        settings = learner.Settings(2, 1, paper_optimizer=True, save_critic_matmuls=True)
        state = learner.initial_state(key, input_size, settings.action_size)
        state["optimizer"] = state["optimizer"]._replace(count=jnp.int32(500))
        state["lagrange"] = jnp.float32(.5)
        reset = jnp.tile(jnp.array([False, False, False, True]), (batch_size, 1))
        valid = jnp.ones_like(reset)
        features = jax.random.normal(jax.random.fold_in(key, 1), (batch_size, length+1, input_size))
        batch = learner.Batch(features, jnp.ones((batch_size,length)), jnp.ones((batch_size,length)),
                              reset, reset, valid, jnp.linspace(.5, 5., batch_size))

        def update(shared):
            return jax.jit(lambda initial: learner.learner_step(
                initial, batch, key, settings, batch_size, rematerialize=False,
                diagnostics=True, reuse_full_batch_embedding=shared))(state)

        old, new = update(False), update(True)
        for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new), strict=True):
            np.testing.assert_allclose(a, b, rtol=3e-5, atol=6e-6)
    finally:
        model.WIDTH, model.HEADS, model.LAYERS, model.TSTEP_WIDTH, model.FF_WIDTH = original
