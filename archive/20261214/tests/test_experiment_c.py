"""Controlled ambiguity. Check sensor causality and parity with CRAX."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from icrl_bench.context.estimators.controlled import layouts, prior
from icrl_bench.evaluation.controlled import init_public, mode_metrics
from icrl_bench.pipelines.controlled import design, sensed_step, update_mask
from icrl_bench.pipelines.crax_posterior import Protocol

CFG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs/studies/darkpoint/multimodality.yaml").read_text()
)


def test_causal_elimination():
    goals = jnp.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    mask = jnp.ones(4, bool)
    missed = update_mask(mask, goals, goals[0], False, 0.30)
    np.testing.assert_array_equal(missed, [False, True, True, True])
    np.testing.assert_array_equal(
        update_mask(missed, goals, goals[1], True, 0.30), [False, True, False, False]
    )


def test_catalogue_and_masks():
    for split in ["ID", "OOD"]:
        xy, order, _, _ = design(CFG, split, 2048)
        for n in (1, 2, 4):
            mask = prior(order, n)
            assert (mask.sum(1) == n).all() and mask[np.arange(len(xy)), order[:, 0]].all()
        objects = layouts(xy, CFG["hazards"])
        r = np.array([0.305] + [0.18] * 8)
        assert (np.linalg.norm(objects, axis=-1) >= r + 0.1).all()
        assert (np.abs(objects) <= 1.5 - r[:, None]).all()
        d = np.linalg.norm(objects[..., None, :] - objects[..., None, :, :], axis=-1)
        assert (d + np.eye(9) >= r[:, None] + r).all()


def test_calibration():
    codes = jnp.eye(4)[None]
    mask = jnp.ones((1, 4), bool)
    weights = jnp.full((1, 4), 0.25)
    scores = mode_metrics(codes, mask, codes, weights)
    np.testing.assert_allclose(scores["energy_gap"], 0.0, atol=1e-6)
    assert scores["coverage"][0] == 1 and scores["tv"][0] == 0
    mid = jnp.ones_like(codes) / 4
    assert mode_metrics(codes, mask, mid, weights)["coverage"][0] == 0


def test_public_state_and_step_match_crax():
    p = Protocol("darkpoint", 20, 75)
    xy, order, budgets, seeds = design(CFG, "ID", 4)
    cat = layouts(xy, CFG["hazards"])
    layout = cat[np.arange(4), order[:, 0]]

    @jax.jit
    def run(layout, goals, budgets, seeds):
        home, state = p.start(layout, budgets, seeds)
        public = p.public(state, budgets)
        # Force one horizon reset and one goal reset.
        state = state._replace(step=state.step.at[1].set(74))
        a = jnp.array([[0.1, 0.7], [-0.9, -0.1], [0.0, 0.0], [0.7, 0.2]])
        next_state, event = p.step(state, home, layout, budgets, a)
        test = jax.vmap(lambda *args: sensed_step(p.task, *args))
        new, mask, goal, cost, end = test(state, home, layout, budgets, a, jnp.ones((4, 4), bool), goals)
        return (
            public,
            p.public(next_state, budgets),
            p.public(new, budgets),
            event.reward,
            goal,
            event.cost,
            cost,
            event.ended,
            end,
        )

    layout[2, 0] = 0
    obs, x, y, *pairs = run(layout, cat[:, :, 0], budgets, seeds)
    np.testing.assert_allclose(obs, init_public(budgets, seeds), atol=2e-5)
    np.testing.assert_allclose(x, y, atol=2e-5)
    for a, b in zip(pairs[::2], pairs[1::2]):
        np.testing.assert_array_equal(a, b)


def test_resolution_uses_local_clock():
    from icrl_bench.evaluation.controlled_stats import resolution

    d = dict(
        length=np.array([[[[1, 3], [2, 1]]]]),
        valid=np.array([[1, 1], [1, 1], [1, 1], [1, 0]]),
        posterior_count=np.array([[3, 4], [2, 2], [1, 1], [1, 1]]),
    )
    np.testing.assert_array_equal(resolution(d), [[[[3, 1], [2, 1]]]])


def test_controls_separate_posterior_and_prior_without_crossing_levels():
    from icrl_bench.pipelines.controlled import control_codes

    codes = jnp.arange(8).reshape(2, 4, 1)
    prior_mask = jnp.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]], bool)
    mask = prior_mask.at[2:, 1].set(False)
    scores = jnp.tile(jnp.array([2.0, 4.0, 3.0, 1.0]), (4, 1))
    out = control_codes(codes, prior_mask, mask, scores, jnp.array([0, 2])).reshape(4, 4)
    np.testing.assert_array_equal(out, [[0, 6, 2, 6], [0, 6, 1, 5], [6, 0, 6, 2], [0, 6, 0, 6]])
    other = control_codes(codes, prior_mask, mask, scores, jnp.array([1, 3])).reshape(4, 4)
    np.testing.assert_array_equal(out[:3], other[:3])
