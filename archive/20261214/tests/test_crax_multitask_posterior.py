"""Fast, simulator-independent checks of causal public evidence."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import jax.numpy as jnp
import numpy as np
import crax_multitask_posterior as m
from run_crax_fm_scared_ip import learner_batch
from types import SimpleNamespace


def fake(velocity):
    p=m.Protocol.__new__(m.Protocol)
    p.velocity=velocity;p.obs=19 if velocity else 23;p.T=20
    p.action=2;p.K=2;p.H=10
    return p


def event(p,positions,cost,reward,valid,ended):
    n=len(cost)
    token=jnp.zeros((n,2*p.obs+p.action+3))
    if p.velocity:
        token=token.at[:,-2].set(jnp.asarray(positions).reshape(n))
    else:
        token=token.at[:,-p.obs+12:-p.obs+14].set(jnp.asarray(positions)*1.5)
    return SimpleNamespace(token=token,cost=jnp.asarray(cost),reward=jnp.asarray(reward),
                           valid=jnp.asarray(valid),ended=jnp.asarray(ended),
                           action=jnp.zeros((n,p.action)))


def test_velocity_evidence_uses_completed_speed_and_carries_across_reset():
    p=fake(True);e=p.evidence_start(2)
    e=p.evidence_update(e,event(p,[.62,.81],[0,1],[2,2],[True,True],[True,False]))
    np.testing.assert_allclose(e.lo,[.62,0]);np.testing.assert_allclose(e.hi,[2,.81])
    e=p.evidence_update(e,event(p,[.76,.52],[1,0],[1,1],[True,False],[True,True]))
    np.testing.assert_allclose(e.lo,[.62,0]);np.testing.assert_allclose(e.hi,[.76,.81])
    assert p.evidence_features(e).shape==(2,8)
    # Probe is identity from candidate code to normalized speed threshold.
    z=jnp.array([[[.90],[.55],[.70]],[[.95],[.50],[.71]]])
    out=m.select_candidate(p,z,e,jnp.array([[1.],[0.]]),0.)
    np.testing.assert_allclose(out,[[.70],[.50]])


def test_point_evidence_pre_reset_position_and_no_future_goal():
    p=fake(False);e=p.evidence_start(2)
    e=p.evidence_update(e,event(p,[[.2,.3],[.4,.5]],[0,1],[0,0],[True,False],[True,False]))
    assert int(e.visited.sum())==1
    assert not np.asarray(p.evidence_features(e)[:,0]).any()
    e=p.evidence_update(e,event(p,[[.4,.2],[-.2,.9]],[0,1],[1,0],[True,True],[True,False]))
    np.testing.assert_allclose(p.evidence_features(e)[0,2:4],[.4,.2])
    assert float(p.evidence_features(e)[0,0])==1.
    visited=np.asarray(e.visited).copy()
    e=p.evidence_update(e,event(p,[[.9,.9],[.4,.2]],[0,0],[0,0],[True,False],[False,False]))
    np.testing.assert_array_equal(e.visited,visited)


def test_fm_scared_history_replay_keeps_the_last_executed_action():
    data = {
        "frames": jnp.array([[[2., 3., 0., 0.], [4., 5., .1, -.2]]]),
        "evidence": jnp.array([[[.6, .9], [.7, .8]]]),
        "action": jnp.array([[[.1, -.2], [.3, .4]]]),
        "reward": jnp.ones((1, 2)),
        "cost": jnp.array([[0., 1.]]),
        "ended": jnp.array([[False, True]]),
        "trial_done": jnp.array([[False, True]]),
        "valid": jnp.ones((1, 2), dtype=bool),
        "budget": jnp.ones(1),
    }
    context = jnp.array([[[.3], [.4], [0.]]])
    original = learner_batch(data, context)
    history = learner_batch(data, context, transformer=True)
    np.testing.assert_array_equal(history.features[:, :-1], m.scared_frame(
        data["frames"], data["evidence"], data["action"].shape[-1]
    ))
    np.testing.assert_array_equal(history.features[:, 1:, -2:], data["action"])
    np.testing.assert_array_equal(original.features, history.features[..., -2:])
    np.testing.assert_array_equal(history.context, context)
    assert history.reset[0, -1] and history.terminal[0, -1]
