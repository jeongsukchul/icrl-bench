import unittest

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.flow.adjoint import AdjointConfig, matching_loss, terminal_cost_adjoint
from icrl_bench.flow.boltzmann import entropy_boltzmann
from icrl_bench.rma.returns import n_step_returns
from icrl_bench.samplers.gmmvi import RewardCostGMMVISampler
from icrl_bench.samplers.integration import (
    StabilizationOptions,
    build_stabilized_sampler,
    update_stabilized_sampler,
)
from icrl_bench.samplers.stable import StabilizedGMMVISampler


class MathTests(unittest.TestCase):
    def test_n_step_terminal_and_bootstrap(self):
        rewards = jnp.asarray([[1.0], [2.0], [3.0], [4.0]])
        values = jnp.full_like(rewards, 10.0)
        discount = jnp.asarray([[1.0], [0.0], [1.0], [1.0]])
        target = n_step_returns(
            rewards,
            values,
            jnp.asarray([20.0]),
            discount,
            jnp.zeros_like(rewards),
            discounting=0.5,
            n_steps=2,
        )
        np.testing.assert_allclose(target[:, 0], [2.0, 2.0, 10.0, 14.0])

    def test_high_cost_hypothesis_and_am_sign(self):
        costs = jnp.asarray([0.0, 0.2, 0.5, 1.0, 2.0])
        logp, entropy, _ = entropy_boltzmann(-costs, 0.75)
        self.assertGreater(float(logp[-1]), float(logp[0]))
        self.assertAlmostEqual(float(entropy), 0.75 * np.log(5), places=4)
        cfg = AdjointConfig(
            steps=1,
            sigma0=0.3,
            inverse_temperature=2.0,
            normalize_terminal_gradient=False,
            clip_terminal_gradient=False,
        )
        gradient = jnp.asarray([[-1.0] + [0.0] * 7])
        adjoint = terminal_cost_adjoint(gradient, cfg)[None]
        states, times, obs = jnp.zeros((1, 1, 8)), jnp.zeros((1, 1, 1)), jnp.zeros((1, 2))

        def loss(drift):
            return matching_loss(
                lambda x, t: jnp.zeros_like(x),
                lambda c, x, t: jnp.broadcast_to(drift, x.shape),
                obs,
                states,
                times,
                adjoint,
                cfg,
            )

        derivative = jax.grad(loss)(jnp.zeros(8))
        self.assertLess(float(derivative[0]), 0.0)

    def test_stabilized_gmmvi_stays_finite_and_bounded(self):
        sampler = StabilizedGMMVISampler(
            jnp.full(2, -1.0),
            jnp.ones(2),
            num_components=5,
            num_envs=16,
            history_batches=2,
            target_beta=-20.0,
        )
        state = sampler.init(jax.random.PRNGKey(0))

        def step(state, key):
            key, draw = jax.random.split(key)
            samples, logq, trace = sampler.sample(state, draw, 16)
            update = sampler.update(state, samples, jnp.linspace(-100.0, 100.0, 16), trace, key)
            return update.state, samples, logq

        step = jax.jit(step)
        for i in range(3):
            state, samples, logq = step(state, jax.random.PRNGKey(i + 1))
            self.assertTrue(np.isfinite(logq).all())
            self.assertLessEqual(float(jnp.max(jnp.abs(samples))), 1.0)
            self.assertTrue(
                all(np.isfinite(a).all() for a in jax.tree_util.tree_leaves(state.model_state.gmm_state))
            )

    def test_cost_budget_violation_increases_beta(self):
        original = RewardCostGMMVISampler(
            jnp.full(2, -1.0),
            jnp.ones(2),
            num_components=5,
            num_envs=16,
            init_std=0.1,
            reward_fraction=0.0,
            cost_initial_beta=1.0,
            cost_budget=0.05,
            cost_score_scale=20.0,
            cost_dual_lr=0.1,
            cost_dual_ema_decay=0.0,
            cost_dual_update="log",
        )
        sampler = build_stabilized_sampler(
            original, num_envs=16, options=StabilizationOptions(history_batches=2)
        )
        state = sampler.init(jax.random.PRNGKey(0))
        samples, _, trace = sampler.sample(state, jax.random.PRNGKey(1), 16)
        update = jax.jit(
            lambda s: update_stabilized_sampler(
                sampler,
                s,
                samples,
                jnp.zeros(16),
                jnp.ones(16),
                trace,
                jax.random.PRNGKey(2),
                cost_constraint_value=jnp.asarray(0.2),
                cost_constraint_valid=jnp.asarray(True),
            )
        )(state)
        self.assertGreater(float(update.metrics["sampler/cost_beta"]), 1.0)


if __name__ == "__main__":
    unittest.main()
