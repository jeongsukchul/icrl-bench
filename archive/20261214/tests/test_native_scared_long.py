"""Native implicit replay frame alignment and complete-episode masks."""
import jax
import numpy as np

from run_crax_native_scared_long import implicit_batch
from icrl_bench.learners.scared import model as net


def test_implicit_frames_and_soft_reset():
    # Four actual transitions across two episodes, then padding.
    token = np.zeros((1, 5, 52), np.float32)
    valid = np.array([[1, 1, 1, 1, 0]], bool)
    budgets = np.array([10.], np.float32)
    # Exact public observation sequence, including terminal observation after reset.
    token[0, :4, :23] = np.arange(4, dtype=np.float32)[:, None]
    token[0, :4, 28:51] = np.arange(1, 5, dtype=np.float32)[:, None]
    token[0, :4, 23] = [10., 8., 10., 9.]
    token[0, :4, 24:26] = [[.2, .3], [.4, .5], [.6, .7], [.8, .9]]
    token[0, :4, 26] = [0., 1., 0., 1.]
    token[0, :4, 27] = [2., 3., 1., 0.]
    token[0, [1, 3], 51] = 1.
    batch = implicit_batch(token, valid, budgets, 2)
    assert batch.features.shape == (1, 6, 27)
    np.testing.assert_array_equal(batch.features[0, :5, 0], [10., 8., 10., 9., 10.])
    np.testing.assert_array_equal(batch.features[0, :5, 24], [0., 0., 1., 0., 1.])
    np.testing.assert_array_equal(batch.features[0, 1:5, -2:], token[0, :4, 24:26])
    np.testing.assert_array_equal(batch.features[0, 1:5, 1:24], token[0, :4, 28:51])
    np.testing.assert_array_equal(batch.reset, [[0, 1, 0, 1, 0]])
    np.testing.assert_array_equal(batch.terminal, [[0, 0, 0, 1, 0]])
    np.testing.assert_array_equal(batch.features[0, 5], np.full(27, net.PAD))

