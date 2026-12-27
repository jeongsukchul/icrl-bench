from types import SimpleNamespace

import numpy as np
from audit_xland import census


def test_count_same_objects_distinct_hidden_tasks():
    a = [[3, 1], [4, 2], [0, 0]]
    b = [[3, 2], [4, 1], [0, 0]]
    bench = SimpleNamespace(
        init_tiles=np.array([a, a[::-1], a, b, b]),
        goals=np.array([[0], [1], [1], [0], [0]]),
        rules=np.array([[[0]], [[0]], [[2]], [[1]], [[1]]]),
    )
    info, pairs = census(bench, np.random.default_rng(7))
    assert info["shared_inventory"] == 5
    assert info["different_goal"] == info["different_rules"] == info["different_either"] == 3
    assert pairs.shape == (1, 2)
    assert pairs[0, 0] == 0 and pairs[0, 1] in (1, 2)


def test_same_goal_control():
    bench = SimpleNamespace(
        init_tiles=np.array([[[3, 1]]] * 3),
        goals=np.array([[0], [1], [1]]),
        rules=np.array([[[1]], [[1]], [[2]]]),
    )
    info, pairs = census(bench, np.random.default_rng(7), same_goal=True)
    assert info["different_goal"] == 0 and info["different_rules"] == 2
    assert set(pairs[0]) == {1, 2}


def test_plan_rank_reversal_and_ties():
    import pytest

    pytest.importorskip("xminigrid")
    from xland_decisions import ranking

    a = np.array([[4, 3, 1], [3, 2, 0], [2, 5, 0]])
    b = np.array([[1, 1, 1], [2, 2, 1], [0, 5, 1]])
    swap, conflict = ranking(np.stack([a, b], axis=1))
    np.testing.assert_array_equal(swap, [True, True, False])
    np.testing.assert_array_equal(conflict, [True, False, False])


def test_inventory_preserves_multiplicity_across_resets():
    import pytest

    pytest.importorskip("xminigrid")
    from xland_inventory import remaining

    candidates = np.array([[800, 801], [800, 800], [802, 802]])
    observed = np.array([[800, 0], [800, 0], [800, 800]])
    assert list(remaining(candidates, observed, 1)) == [2, 2, 1]
