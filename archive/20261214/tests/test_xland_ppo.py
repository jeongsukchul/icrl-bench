import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.ppo.xland import ActorCritic, Context, Policy, advantages, context_slots, logp, loss


def test_terminal_discount_and_boundary():
    rewards = jnp.array([[0.0], [1.0], [0.0]])
    ends = jnp.array([[False], [True], [False]])
    v = jnp.array([[0.1], [0.2], [0.3]])
    a = advantages(rewards, ends, v, jnp.array([1.0]), gamma=0.5, lam=1.0)
    np.testing.assert_allclose(a[:, 0], [0.4, 0.8, 0.2], atol=1e-6)


def test_task_code_visibility_and_parity():
    obs = jnp.ones((2, 5, 5, 2), dtype=jnp.uint8).at[:, 3, 2, :].set(jnp.array([4, 5], dtype=jnp.uint8))
    goal = jnp.tile(jnp.array([1, 3, 2, 0, 0]), (2, 1))
    r = jnp.zeros((2, 4, 7), jnp.uint8)
    r = r.at[0, 0].set(jnp.array([1, 4, 5, 3, 2, 0, 0], dtype=jnp.uint8))
    r = r.at[1, 0].set(jnp.array([3, 4, 5, 7, 2, 3, 2], dtype=jnp.uint8))
    slots = context_slots(goal, r)
    np.testing.assert_array_equal(slots[:, 5], [0, 86])
    net = Policy()
    p = net.init(jax.random.PRNGKey(1), obs, goal, r)
    logits, v = net.apply(p, obs, goal, r)
    z = Context().apply({"params": p["params"]["context"]}, goal, r)
    assert z.shape == (2, 32)
    np.testing.assert_array_equal(np.rint(np.array(z[:, :9]) * 156), slots)
    l2, v2 = ActorCritic().apply({"params": p["params"]["actor_critic"]}, obs, z)
    np.testing.assert_allclose(logits, l2)
    np.testing.assert_allclose(v, v2)
    hidden, _ = net.apply(p, obs, goal, jnp.zeros_like(r))
    np.testing.assert_allclose(hidden[0], hidden[1])
    permuted, _ = net.apply(p, obs, goal, r[:, ::-1, :])
    np.testing.assert_allclose(logits, permuted, atol=1e-6)
    actions = jnp.array([0, 2])
    batch = (obs, goal, r, actions, logp(logits, actions), v, jnp.array([-1.0, 1.0]), jnp.array([0.0, 1.0]))
    (_, m), grad = jax.value_and_grad(loss, has_aux=True)(p, batch)
    assert abs(m[-1]) < 1e-7
    assert all(np.isfinite(g).all() for g in jax.tree.leaves(grad))
    assert np.linalg.norm(grad["params"]["context"]["Dense_1"]["kernel"]) > 0


def test_batched_steps_use_lane_task_not_default():
    import pytest

    x = pytest.importorskip("xminigrid")
    env, p = x.make("XLand-MiniGrid-R1-9x9")
    from xminigrid.types import RuleSet

    rs = RuleSet(
        goal=jnp.array([1, 3, 1, 0, 0]),
        rules=jnp.zeros((4, 7), jnp.uint8),
        init_tiles=jnp.array([[3, 1], [3, 2]], jnp.uint8),
    )
    custom = p.replace(ruleset=rs)
    state = env.reset(custom, jax.random.PRNGKey(1))
    state = state.replace(
        state=state.state.replace(agent=state.state.agent.replace(pocket=jnp.array([3, 1], jnp.uint8)))
    )

    @jax.jit
    def compare(t):
        return env.step(p, t, 3), env.step(custom, t, 3)

    a, b = compare(state)
    assert a.reward == b.reward and a.reward > 0


def test_learned_codes_and_counterfactual_metrics():
    from xland_ambiguity import contrast

    obs = jnp.full((2, 5, 5, 2), 3, dtype=jnp.uint8)
    g = jnp.array([[1, 3, 2, 0, 0]] * 2)
    r = jnp.zeros((2, 4, 7), dtype=jnp.uint8).at[0, 0, 0].set(2)
    for d in [32, 64]:
        net = Policy(d)
        p = net.init(jax.random.PRNGKey(3), obs, g, r)
        z = Context(d).apply({"params": p["params"]["context"]}, g, r)
        assert z.shape == (2, d)
        logits, v = net.apply(p, obs, g, r)
        alt = ActorCritic(d).apply({"params": p["params"]["actor_critic"]}, obs, z)
        np.testing.assert_allclose(logits, alt[0])
        np.testing.assert_allclose(v, alt[1])
        grad = jax.grad(
            lambda h: ActorCritic(d).apply({"params": p["params"]["actor_critic"]}, obs, h)[0].sum()
        )(z)
        assert jnp.all(jnp.isfinite(grad)) and jnp.all(jnp.abs(grad) > 0)
    a, b = jnp.log(jnp.array([[0.9, 0.1], [0.1, 0.9]]))
    js, skl, tv, different = contrast(a, b)
    np.testing.assert_allclose(tv, 0.8, atol=1e-6)
    assert different and 0 < js < jnp.log(2.0) and skl > js
    np.testing.assert_allclose(contrast(a, a)[:3], 0, atol=1e-6)
