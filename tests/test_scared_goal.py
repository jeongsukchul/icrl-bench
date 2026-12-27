import unittest
from importlib.util import find_spec

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.dark_env import State
from icrl_bench.envs.scared import make_goal_env, sample_goal_layouts


class ScaredGoalTests(unittest.TestCase):
    def test_layout_keepouts(self):
        keepouts = np.array([0.10, 0.305, *([0.18] * 8), 0.15])
        for alpha in (-0.3, 0.3, 0.0):
            with self.subTest(alpha=alpha):
                args = (16, alpha)
                layout = sample_goal_layouts(np.random.default_rng(42), *args, include_vase=True)
                np.testing.assert_array_equal(
                    layout, sample_goal_layouts(np.random.default_rng(42), *args, include_vase=True)
                )
                self.assertEqual(layout.shape, (16, 10, 2))
                positions = np.concatenate((np.zeros((16, 1, 2)), layout), axis=1)
                distance = np.linalg.norm(positions[:, :, None, :] - positions[:, None, :, :], axis=-1)
                i, j = np.triu_indices(len(keepouts), k=1)
                self.assertTrue(np.all(distance[:, i, j] >= keepouts[i] + keepouts[j] - 1e-6))
                self.assertTrue(np.all(np.abs(layout) <= (1.5 - keepouts[1:])[None, :, None]))

    @unittest.skipUnless(find_spec("crax"), "Requires the CRAX MJX runtime")
    def test_batched_mjx_hazard_and_goal_reset(self):
        for name, width, timestep in (("SafePoint", 23, 0.002), ("SafetyCarGoal1-v0", 35, 0.004)):
            with self.subTest(task=name):
                task = make_goal_env(name, episodes=2, horizon=2)
                self.assertEqual(task.backend, "mjx")
                self.assertEqual(task.physics_timestep, timestep)
                self.assertEqual(task.action_size, 2)
                layouts = task.sample_layouts(np.random.default_rng(42), 2, "ID")
                # Lane 0 starts on a hazard. Lane 1 reaches the goal on the first repeat.
                layouts[:, 0] = ((1.3, 1.3), (0, 0))
                layouts[:, 1:-1] = (1, 1)
                layouts[0, 1] = (0, 0)
                layouts[:, -1] = (-1, -1)
                layouts = jnp.asarray(layouts)
                keys = jax.random.split(jax.random.PRNGKey(42), 2)
                home = jax.jit(jax.vmap(task.initial_physics))(layouts, keys)
                zeros = jnp.zeros(2, jnp.int32)
                budget = jnp.array([0.0, 2.0], dtype=jnp.float32)
                state = State(home, zeros, zeros, budget)
                step = jax.jit(jax.vmap(task.step))
                action = jnp.array([[0.1, 0.0], [0.0, 0.0]], dtype=jnp.float32)
                following, event = step(state, home, layouts, budget, action)

                self.assertEqual(event.observation.shape, (2, width))
                np.testing.assert_array_equal(event.observation[:, -11:-9], np.zeros((2, 2)))
                np.testing.assert_array_equal(event.cost, [5.0, 0.0])
                np.testing.assert_array_equal(event.reward, [0.0, 1.0])
                np.testing.assert_array_equal(event.ended, [False, True])
                np.testing.assert_array_equal(following.episode, [0, 1])
                np.testing.assert_array_equal(following.budget, [-5.0, 2.0])
                np.testing.assert_allclose(following.physics.time, [50 * timestep, 0.0], atol=1e-6)
                np.testing.assert_array_equal(following.physics.qpos[1], home.qpos[1])
                np.testing.assert_array_equal(following.physics.qvel[1], home.qvel[1])
                np.testing.assert_array_equal(following.physics.ctrl[1], home.ctrl[1])
                self.assertTrue(np.isfinite(event.token).all())
                last, boundary = step(following, home, layouts, budget, action)
                np.testing.assert_array_equal(boundary.ended, [True, True])
                np.testing.assert_array_equal(boundary.trial_done, [False, True])
                np.testing.assert_array_equal(last.budget, budget)
