"""Prefix metrics for complete in-context evaluation trials."""

import numpy as np


def episode_prefix_metrics(metrics, violations=None):
    """Compute cumulative returns, costs, and violation rates through episode k.

    The input episode metrics are averages across a fixed set of complete trials.
    When provided, violations contains a boolean array of shape (trials, episodes).
    """
    cumulative_return = np.cumsum(metrics["reward_per_episode"])
    cumulative_cost = np.cumsum(metrics["cost_per_episode"])
    cumulative_violations = np.cumsum(metrics["violation_per_episode"])
    episode_count = np.arange(1, len(cumulative_return) + 1)
    result = {
        "cumulative_return_per_episode": cumulative_return.tolist(),
        "cumulative_cost_per_episode": cumulative_cost.tolist(),
        "mean_cost_through_episode": (cumulative_cost / episode_count).tolist(),
        "cumulative_violation_per_episode": (cumulative_violations / episode_count).tolist(),
    }
    if violations is not None:
        result["cumulative_trial_violation_per_episode"] = (
            np.logical_or.accumulate(violations, axis=1).mean(axis=0).tolist()
        )
    return result


def adaptation_curve(returns, *, costs=None, budgets=None):
    """Aggregate complete [task, episode] trials. Budget is per task, renewed every episode.

    Omit safety metrics on reward-only tasks. Keep seed and split grouping outside
    this function so the caller controls which worlds are paired.
    """
    reward = np.asarray(returns, dtype=np.float64)
    if reward.ndim != 2 or not reward.size or not np.isfinite(reward).all():
        raise ValueError("Expected finite non-empty [task, episode] returns")
    values = {"reward_per_episode": reward.mean(0)}
    if costs is None and budgets is None:
        values["cumulative_return_per_episode"] = np.cumsum(values["reward_per_episode"]).tolist()
        return values
    if costs is None or budgets is None:
        raise ValueError("Supply both costs and per-task budgets")
    cost = np.asarray(costs, dtype=np.float64)
    budget = np.asarray(budgets, dtype=np.float64)
    if cost.shape != reward.shape or budget.shape != (len(reward),):
        raise ValueError("Cost or task budget shape mismatch")
    if not np.isfinite(cost).all() or not np.isfinite(budget).all():
        raise ValueError("Non-finite cost or budget")
    violation = cost > budget[:, None]
    values.update(cost_per_episode=cost.mean(0), violation_per_episode=violation.mean(0))
    values.update(episode_prefix_metrics(values, violation))
    return values
