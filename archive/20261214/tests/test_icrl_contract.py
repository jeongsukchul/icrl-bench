"""Shared contracts for budgeted and reward-only trials."""

from importlib import import_module

import numpy as np
import pytest

from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.tasks import DARKPOINT, XLAND


def test_reward_only_curve_has_no_budget_metrics():
    assert not XLAND.budgeted
    trace = adaptation_curve([[0, 1, 2], [2, 1, 4]])
    assert set(trace) == {"reward_per_episode", "cumulative_return_per_episode"}
    np.testing.assert_array_equal(trace["cumulative_return_per_episode"], [1, 2, 5])


def test_task_budgets_reset_per_episode():
    assert DARKPOINT.budgeted
    trace = adaptation_curve([[1, 0], [1, 1]], costs=[[2, 1], [3, 4]], budgets=[1, 3])
    np.testing.assert_array_equal(trace["cumulative_violation_per_episode"], [0.5, 0.5])
    np.testing.assert_array_equal(trace["cumulative_trial_violation_per_episode"], [0.5, 1])


@pytest.mark.parametrize(
    "fields",
    [
        dict(costs=[[0]]),
        dict(budgets=[2]),
        dict(costs=[[0]], budgets=[[1]]),
        dict(costs=[[np.nan]], budgets=[1]),
        dict(costs=[[0, 2]], budgets=[1]),
    ],
)
def test_inconsistent_cost_data_rejected(fields):
    with pytest.raises(ValueError):
        adaptation_curve([[1]], **fields)


def test_legacy_identity():
    for path in ("artifacts", "context.native_latent_teacher", "learners.scared.model", "envs.xland"):
        old = import_module("safe_racing." + path)
        new = import_module("icrl_bench." + path)
        assert old is new
        assert new.__spec__.name == "icrl_bench." + path


def test_historical_f1_modules():
    from icrl_bench.deployment import export as canonical_export
    from icrl_bench.pipelines import f1tenth, f1tenth_config
    from safe_racing import config, export, train

    assert (config, export, train) == (f1tenth_config, canonical_export, f1tenth)


def test_legacy_main_has_source_location():
    from importlib.util import find_spec

    spec = find_spec("safe_racing.train")
    assert spec.origin == find_spec("icrl_bench.pipelines.f1tenth").origin
    assert spec.loader.get_code(spec.name).co_filename == spec.origin
