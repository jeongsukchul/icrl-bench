import unittest

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context.estimators.alignment import history_alignment


class HistoryAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.labels = jnp.eye(3)
        self.projected = jnp.repeat(self.labels[:, None, :], 4, axis=1)
        self.valid = jnp.array([[1,1,1,1], [1,1,0,0], [0,0,0,0]], bool)

    def test_task_negatives_and_mask(self):
        for kind in ("cosine", "infonce"):
            def objective(h, target):
                return history_alignment(h, target, self.valid, kind=kind, temperature=.2)[0]
            expected = 0 if kind == "cosine" else .2*np.log1p(np.exp(-5))
            self.assertAlmostEqual(float(objective(self.projected, self.labels)), expected, places=6)
            self.assertGreater(float(objective(self.projected, self.labels[::-1])), expected)
            h = self.projected.at[:, 0].set(20).at[2].set(jnp.nan)
            self.assertAlmostEqual(float(objective(h, self.labels)), expected, places=6)
            dh, dt = jax.grad(objective, (0,1))(h, self.labels)
            self.assertTrue(np.isfinite(dh).all())
            np.testing.assert_array_equal(dt, 0.)
            np.testing.assert_array_equal(dh[:,0], 0.)
            np.testing.assert_array_equal(dh[~self.valid], 0.)

    def test_empty_and_single_task(self):
        for kind in ("cosine", "infonce"):
            for mask in (jnp.zeros_like(self.valid), self.valid.at[1].set(False)):
                def fn(h):
                    return history_alignment(h, self.labels, mask, kind=kind, temperature=.2)[0]
                self.assertEqual(float(fn(self.projected)),0.)
                grad = jax.grad(fn)(jnp.zeros_like(self.projected))
                self.assertTrue(np.isfinite(grad).all())

    def test_timestep_weights_and_inactive_negatives(self):
        # Two eligible layouts have 3 and 1 time positions. The last layout
        # contributes no negatives if only its first empty frame is valid.
        valid = self.valid.at[2, 0].set(True)
        pred = self.projected.at[0, 1:].set(self.labels[1])
        labels = self.labels.at[2].set(self.labels[1])
        for kind in ("cosine", "infonce"):
            val, stats = history_alignment(pred, labels, valid, kind=kind, temperature=.2)
            expected = .5 if kind == "cosine" else .1*(np.logaddexp(0, 5)+np.logaddexp(0, -5))
            self.assertAlmostEqual(float(val), expected, places=6)
            self.assertAlmostEqual(float(stats['active_layouts']), 2.)
            self.assertAlmostEqual(float(stats['batch_top1']), .5)
            self.assertAlmostEqual(float(stats['positive_cosine']), .5)

    def test_bad_configuration(self):
        for kind, temperature in (("other", .2), ("infonce", 0.)):
            with self.assertRaises(ValueError):
                history_alignment(self.projected, self.labels, self.valid, kind=kind, temperature=temperature)
        with self.assertRaises(ValueError):
            history_alignment(self.projected, self.labels[:2], self.valid, kind="cosine", temperature=.2)
