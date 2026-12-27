"""Paired invariants for the optimized DarkPoint SCARED execution paths."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from icrl_bench.learners.scared import device, learner, model
from icrl_bench.learners.scared.packing import Layout, Packing
from icrl_bench.pipelines import device_replay, fm_collector


def test_packing_is_per_trial_and_keeps_the_bootstrap():
    with patch.multiple(model, WIDTH=8, HEADS=2, LAYERS=1, TSTEP_WIDTH=8, FF_WIDTH=16, FF_DROPOUT=0.0):
        n, t = 4, 8
        lengths = jnp.array([7, 2, 8, 3])
        valid = jnp.arange(t)[None] < lengths[:, None]
        frames = jax.random.normal(jax.random.PRNGKey(17), (n, t + 1, 6))
        frames = jnp.where((jnp.arange(t + 1)[None] <= lengths[:, None])[..., None], frames, model.PAD)
        resets = (jnp.arange(t) == 1) & valid
        done = jnp.zeros_like(valid).at[2, -1].set(True)
        batch = learner.Batch(
            frames,
            valid * 0.3,
            valid * 1.0,
            resets | done,
            done,
            valid,
            jnp.array([0.5, 8.0, 1.0, 9.0]),
            frames[..., :2],
        )
        key = jax.random.PRNGKey(20)
        state = learner.initial_state(key, 6, 2, context_size=2)
        state["lagrange"] = jnp.float32(0.9)
        state["optimizer"] = state["optimizer"]._replace(count=jnp.int32(1001))
        settings = learner.Settings(2, 3, paper_optimizer=True, save_critic_matmuls=True)
        layout = Layout(2, 3, 24)
        assert layout.fits(np.array(lengths))

        def run(plan):
            return jax.jit(
                lambda state, batch: learner.learner_step(
                    state,
                    batch,
                    key,
                    settings,
                    n,
                    reuse_full_batch_embedding=True,
                    diagnostics=True,
                    rematerialize=False,
                    layout=plan,
                )
            )(state, batch)

        old, x = run(None)
        new, y = run(layout)
        assert y.pop("packing_ok")
        for a, b in zip(x.pop("raw_targets"), y.pop("raw_targets"), strict=True):
            np.testing.assert_allclose(a[0][valid], b[0][valid], atol=1e-5, rtol=1e-5)
        for a, b in zip(jax.tree.leaves((old, x)), jax.tree.leaves((new, y)), strict=True):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
        assert not Packing.build(valid.at[0, 2].set(False), layout).fits
        assert not Packing.build(valid, Layout(2, 2, 24)).fits
        assert not Packing.build(valid, Layout(2, 3, 15)).fits


def test_replay_preserves_ledger_rng_and_hybrid_order():
    r = device.Replay(5, 0)
    rows = {k: np.zeros((8, 8), np.float32) for k in learner.Batch._fields}
    rows["features"] = np.arange(8, dtype=np.float32)[:, None, None]
    rows["valid"] = np.arange(8)[None, :] < np.arange(1, 9)[:, None]
    for a, b in [(0, 3), (3, 8)]:
        r.append({k: v[a:b] for k, v in rows.items()})
    rng = np.random.default_rng(20)
    idx, n, count = r.plan(rng, 4, 8, 91, True)
    old = np.random.default_rng(20)
    expected = 0
    for ids in idx[:n]:
        assert expected < 91
        selection = old.integers(0, 5, size=4) + 3
        np.testing.assert_array_equal(np.asarray(r.data.features)[ids, 0, 0], selection)
        expected += sum(selection + 1)
    assert count == expected and expected >= 91
    assert old.random() == rng.random()
    valid_lengths = np.array([2, 3, 7, 8])
    ids = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 2, 2, 3], [0, 1, 0, 1]])
    assert list(device.schedule(valid_lengths, ids, 4, Layout(2, 3, 24))) == [
        (0, 2, True),
        (2, 3, False),
        (3, 4, True),
    ]
    assert list(device.schedule(valid_lengths, ids, 3, None)) == [(0, 3, False)]


def test_async_write_completion_and_error_propagation(tmp_path):
    path = tmp_path / "replay.npz"

    def save(p, rows):
        np.savez_compressed(p, **rows)

    with device_replay.Writes(save, True) as w:
        w.submit(path, dict(x=jnp.arange(3)))
    with np.load(path) as data:
        np.testing.assert_array_equal(data["x"], np.arange(3))
    with pytest.raises(FileNotFoundError), device_replay.Writes(save, True) as w:
        w.submit(tmp_path / "missing" / "bad.npz", {"x": jnp.ones(3)})


def test_sparse_noise_indices_survive_gather_and_scatter():
    from icrl_bench.context.estimators.native_direct_z import Velocity

    key = jax.random.PRNGKey(22)
    x = jax.random.normal(key, (40, 4))
    model = dict(
        params=dict(head=Velocity(3).init(key, jnp.ones((40, 3)), jnp.ones((40, 1)), x)),
        stats=dict(z_mean=jnp.ones(3) * 0.2, z_std=jnp.ones(3) * 0.8),
    )
    args = (model, x, None, key, key)
    for readout in ("sample", "mean"):
        arm = dict(estimator="fm", readout=readout)
        options = dict(particles=16, nfe=2, noise_seed=77, dim=3)
        dense = fm_collector.make_sampler(arm, **options)
        z = dense(*args)[0]
        if readout == "sample":
            single = fm_collector.make_sampler(arm, **options, select_first=True)
            np.testing.assert_allclose(z, single(*args)[0], atol=1e-5, rtol=1e-5)
        compact = jax.jit(dense)
        for size in (1, 8, 13, 25, 36):
            mask = jax.random.permutation(key, jnp.arange(40)) < size
            out = compact(*args, refresh=mask)[0]
            np.testing.assert_allclose(z[mask], out[mask], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        fm_collector.make_sampler(
            dict(estimator="fm", readout="tilt", temperature=0.2),
            **options,
            select_first=True,
            cost_fn=lambda *a: None,
        )


def test_profiles_fail_on_invalid_pairings():
    args = SimpleNamespace(execution="shared", pack=True, replay_trials=64, async_replay=True)
    assert device.options(args, 32, 8)["effective_microbatch"] == 32
    with pytest.raises(ValueError):
        device.options(args, 16, 8)
    args.execution = "scan"
    with pytest.raises(ValueError):
        device.options(args, 32, 8)


def test_device_replay_partial_quota_and_truncated_bootstrap():
    import run_crax_fm_scared_tilt as runner

    from icrl_bench.context.native_latent_teacher import Rollout
    from icrl_bench.envs.crax.dark_env import Transition
    from icrl_bench.pipelines.crax_posterior import Trace
    from icrl_bench.pipelines.fm_collector import Collection

    frames = jnp.arange(60, dtype=jnp.float32).reshape((4, 3, 5))
    context = frames[..., :2]
    valid = jnp.arange(4)[:, None] < jnp.array([3, 1, 0])
    x = jnp.zeros_like(valid, dtype=jnp.float32)
    flags = jnp.zeros_like(valid)
    event = Transition(frames, context / 100.0, x, x, x, x, flags, flags, valid, frames)
    roll = Rollout(frames, context, context, x, context, context, x, x, x, x, valid, flags)
    result = Collection(roll, Trace(frames, frames[..., :1], event), flags, x, None)
    budgets = jnp.arange(3, dtype=jnp.float32)
    for use_evidence in (False, True):
        expected = runner.replay_rows(
            SimpleNamespace(action=2), result, None, budgets, None, use_evidence=use_evidence
        )
        saved, counts = device_replay.replay_rows(result, budgets, 2, use_evidence)
        np.testing.assert_array_equal(counts, [3, 1])
        for k, value in expected.items():
            np.testing.assert_array_equal(saved[k], value, err_msg=k)
        np.testing.assert_array_equal(saved["context"][1, 1], context[1, 1])
        np.testing.assert_array_equal(saved["features"][1, 1, -2:], event.action[0, 1])
        assert np.all(saved["features"][1, 2:] == model.PAD)


def test_training_resume_commits_replay_first(tmp_path, monkeypatch):
    """Drive the real runner across a restart with a small deterministic replay source."""
    import json

    import run_crax_fm_scared_tilt as runner

    from icrl_bench.context.native_latent_teacher import Rollout
    from icrl_bench.envs.crax.dark_env import Transition
    from icrl_bench.pipelines.crax_posterior import Trace
    from icrl_bench.pipelines.fm_collector import Collection

    monkeypatch.setattr(runner.fm, "evaluate", lambda *a: None)
    args = SimpleNamespace(
        execution="shared",
        pack=False,
        async_replay=True,
        no_event_summary=True,
        arm="scared",
        replay_trials=5,
        seed=42,
        round_steps=8,
        eval_every=8,
        total_steps=None,
        utd=0,
        updates_per_round=1,
        worlds=4,
    )
    proto = SimpleNamespace(action=2, scenarios=lambda *a: (None, jnp.ones(4), None))

    def collect(*unused):
        x = jnp.zeros((3, 4))
        flags = x.astype(bool)
        valid = jnp.arange(3)[:, None] < jnp.array([2, 2, 2, 2])
        frames = jnp.arange(60, dtype=jnp.float32).reshape(3, 4, 5) / 60
        acts = frames[..., :2]
        event = Transition(frames, acts, x, x, x, x, flags, flags, valid, frames)
        roll = Rollout(frames, frames[..., :0], acts, x, acts, acts, x, x, x, x, valid, flags)
        return Collection(roll, Trace(frames, x[..., None], event), flags, x, None)

    def drive(name, steps):
        args.steps = steps
        dst = tmp_path / name
        (dst / "replay").mkdir(parents=True, exist_ok=True)
        runner.train(
            args,
            proto,
            None,
            None,
            learner.Settings(2, 1),
            None,
            initial,
            collect,
            dst,
            0,
            batch_size=4,
            microbatch=4,
            prune_replay=True,
        )
        record = json.loads((dst / "complete.json").read_text())
        assert record["updates"] == steps // 8
        assert record["sampled_transitions"] == steps
        assert all((dst / name).exists() for name in record["chunks"])
        return record["checkpoint_sha256"]

    with patch.multiple(model, WIDTH=8, HEADS=2, LAYERS=1, TSTEP_WIDTH=8, FF_WIDTH=16, FF_DROPOUT=0.0):
        initial = learner.initial_state(jax.random.PRNGKey(2), 5, 2)
        drive("resume", 16)
        assert drive("resume", 24) == drive("straight", 24)


def test_padded_critic_never_reuses_the_last_real_token():
    # Cover both an actual final valid token and spare compact capacity.
    valid = jnp.array([[True, False, False], [True, True, True]])
    packing = Packing.build(valid, Layout(1, 1, 6))
    h = jnp.arange(1, 7, dtype=jnp.float32).reshape(2, 3, 1)
    captured = []

    def inspect(weights, hidden, actions, discounts):
        captured.append(hidden)
        return hidden + actions

    out = packing.critic(inspect, None, h, h, None)
    np.testing.assert_array_equal(captured[0].ravel(), [1, 4, 5, 6, 0, 0])
    np.testing.assert_array_equal(out[..., 0], jnp.where(valid, 2 * h[..., 0], 0))

    def loss(x):
        return packing.critic(lambda w, z, a, d: z + a, None, x, x, None).sum()

    np.testing.assert_array_equal(jax.grad(loss)(h)[..., 0], valid * 2)


def test_fused_replay_preserves_the_original_rng_partition():
    """Targets use the original action streams, TD head draws and embedding dropout."""
    with patch.multiple(model, WIDTH=8, HEADS=2, LAYERS=1, TSTEP_WIDTH=8, FF_WIDTH=16, FF_DROPOUT=0.0):
        key = jax.random.PRNGKey(103)
        valid = jnp.arange(6) < jnp.array([[6], [4], [2], [3]])
        frames = jax.random.normal(key, (4, 7, 6))
        batch = learner.Batch(
            frames,
            valid * 0.1,
            valid * 0.75,
            jnp.zeros_like(valid),
            jnp.zeros_like(valid),
            valid,
            jnp.ones(4),
            frames[..., :2],
        )
        state = learner.initial_state(key, 6, 2, context_size=2)
        state["optimizer"] = state["optimizer"]._replace(count=jnp.int32(1001))
        settings = learner.Settings(2, 2, paper_optimizer=True, save_critic_matmuls=True)

        def compare(b, init, cfg, layout):
            def run(size, **kw):
                return jax.jit(
                    lambda x, y: learner.learner_step(x, y, key, cfg, microbatch=size, diagnostics=True, **kw)
                )(init, b)

            ref, before = run(2)
            fast, after = run(
                4, rng_microbatch=2, reuse_full_batch_embedding=True, rematerialize=False, layout=layout
            )
            assert after.pop("packing_ok")
            for a, y in zip(before.pop("raw_targets"), after.pop("raw_targets"), strict=True):
                np.testing.assert_allclose(a.reshape(y.shape)[0][valid], y[0][valid], atol=2e-5, rtol=2e-5)
            for a, y in zip(jax.tree.leaves((ref, before)), jax.tree.leaves((fast, after)), strict=True):
                np.testing.assert_allclose(a, y, atol=2e-5, rtol=2e-5)

        compare(batch, state, settings, Layout(2, 3, 18))
        explicit = learner.Settings(
            2, 2, public_size=3, belief_size=2, context_size=2, paper_optimizer=True, save_critic_matmuls=True
        )
        init = learner.initial_state(key, 6, 2, head_input_size=5, head_width=8)
        init["optimizer"] = init["optimizer"]._replace(count=jnp.int32(1001))
        plan = Layout(0, 0, 18)
        assert plan.fits(np.array([6, 4, 2, 3])) and not plan.fits(np.array([6, 6, 6, 5]))
        compare(batch, init, explicit, plan)
