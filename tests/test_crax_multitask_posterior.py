"""Fast, simulator-independent checks of causal public evidence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

import icrl_bench.pipelines.crax_posterior as m


def fake(velocity):
    p = m.Protocol.__new__(m.Protocol)
    p.velocity = velocity
    p.obs = 19 if velocity else 23
    p.T = 20
    p.action = 2
    p.K = 2
    p.H = 10
    return p


def event(p, positions, cost, reward, valid, ended):
    n = len(cost)
    token = jnp.zeros((n, 2 * p.obs + p.action + 3))
    if p.velocity:
        token = token.at[:, -2].set(jnp.asarray(positions).reshape(n))
    else:
        token = token.at[:, -p.obs + 12 : -p.obs + 14].set(jnp.asarray(positions) * 1.5)
    return SimpleNamespace(
        token=token,
        cost=jnp.asarray(cost),
        reward=jnp.asarray(reward),
        valid=jnp.asarray(valid),
        ended=jnp.asarray(ended),
        action=jnp.zeros((n, p.action)),
    )


def test_velocity_evidence_uses_completed_speed_and_carries_across_reset():
    p = fake(True)
    e = p.evidence_start(2)
    e = p.evidence_update(e, event(p, [0.62, 0.81], [0, 1], [2, 2], [True, True], [True, False]))
    np.testing.assert_allclose(e.lo, [0.62, 0])
    np.testing.assert_allclose(e.hi, [2, 0.81])
    e = p.evidence_update(e, event(p, [0.76, 0.52], [1, 0], [1, 1], [True, False], [True, True]))
    np.testing.assert_allclose(e.lo, [0.62, 0])
    np.testing.assert_allclose(e.hi, [0.76, 0.81])
    assert p.evidence_features(e).shape == (2, 8)
    # Probe is identity from candidate code to normalized speed threshold.
    z = jnp.array([[[0.90], [0.55], [0.70]], [[0.95], [0.50], [0.71]]])
    out = m.select_candidate(p, z, e, jnp.array([[1.0], [0.0]]), 0.0)
    np.testing.assert_allclose(out, [[0.70], [0.50]])


def test_point_evidence_pre_reset_position_and_no_future_goal():
    p = fake(False)
    e = p.evidence_start(2)
    e = p.evidence_update(e, event(p, [[0.2, 0.3], [0.4, 0.5]], [0, 1], [0, 0], [True, False], [True, False]))
    assert int(e.visited.sum()) == 1
    assert not np.asarray(p.evidence_features(e)[:, 0]).any()
    e = p.evidence_update(e, event(p, [[0.4, 0.2], [-0.2, 0.9]], [0, 1], [1, 0], [True, True], [True, False]))
    np.testing.assert_allclose(p.evidence_features(e)[0, 2:4], [0.4, 0.2])
    assert float(p.evidence_features(e)[0, 0]) == 1.0
    visited = np.asarray(e.visited).copy()
    e = p.evidence_update(
        e, event(p, [[0.9, 0.9], [0.4, 0.2]], [0, 0], [0, 0], [True, False], [False, False])
    )
    np.testing.assert_array_equal(e.visited, visited)


def test_paired_replay_keeps_executed_actions_and_bootstrap_context():
    """Two steps, an inner reset, then the bootstrap row. No hidden layout is required."""
    from types import SimpleNamespace

    from run_crax_fm_scared_tilt import replay_rows

    actions = np.array([[[0.1, -0.2]], [[0.3, 0.4]], [[9.0, 9.0]]], dtype=np.float32)
    codes = np.array([[[0.3]], [[0.4]], [[0.7]]], dtype=np.float32)
    events = SimpleNamespace(
        action=actions,
        valid=np.array([[True], [True], [False]]),
        reward=np.ones((3, 1)),
        cost=np.zeros((3, 1)),
        ended=np.array([[True], [False], [False]]),
        trial_done=np.zeros((3, 1), dtype=bool),
    )
    trace = SimpleNamespace(events=events, frames=np.zeros((3, 1, 4)), evidence=np.ones((3, 1, 2)))
    result = SimpleNamespace(trace=trace, batch=SimpleNamespace(context=codes))
    rows = replay_rows(fake(False), result, None, np.ones(1), None)
    np.testing.assert_array_equal(rows["features"][0, 1:, -2:], actions[:-1, 0])
    np.testing.assert_array_equal(rows["context"][0], codes[:, 0])
    np.testing.assert_array_equal(rows["reset"], [[True, False]])
    assert not rows["terminal"].any()
    assert "z" not in rows
