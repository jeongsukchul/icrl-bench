"""First-episode n-step collision targets, including censored timeouts."""

import numpy as np


def stride_targets(costs, values, done, truncated, timeout_bootstrap, *, stride, n_steps, gamma):
    costs = np.asarray(costs, np.float64)
    horizon, worlds = costs.shape
    if horizon % stride or n_steps % stride:
        raise ValueError("All survivor bootstrap endpoints must be on the saved stride grid")
    if not 0 < gamma <= 1:
        raise ValueError("Discount must be in (0,1]")
    starts = np.arange(0, horizon, stride)
    requested = np.minimum(starts + n_steps, horizon)[:, None]
    has_terminal = done.any(0)
    first = np.where(has_terminal, done.argmax(0) + 1, horizon)
    valid = starts[:, None] < first[None]
    endpoints = np.maximum(starts[:, None], np.minimum(requested, first[None]))
    powers = gamma ** np.arange(horizon + 1, dtype=np.float64)
    prefix = np.concatenate([np.zeros((1, worlds)), np.cumsum(costs * powers[:-1, None], 0)], 0)
    columns = np.arange(worlds)[None]
    observed = (prefix[endpoints, columns] - prefix[starts]) / powers[starts, None]
    survivor_value = values[np.minimum(requested[:, 0] // stride, len(values) - 1)]
    first_timeout = has_terminal & truncated[np.maximum(first - 1, 0), np.arange(worlds)]
    first_timeout &= costs[np.maximum(first - 1, 0), np.arange(worlds)] == 0
    terminal_before_endpoint = has_terminal[None] & (first[None] <= requested)
    timeout_value = timeout_bootstrap[np.maximum(first - 1, 0), np.arange(worlds)]
    bootstrap = np.where(
        terminal_before_endpoint, np.where(first_timeout[None], timeout_value[None], 0.0), survivor_value
    )
    bootstrap *= gamma ** (endpoints - starts[:, None])
    observed = np.where(valid, observed, 0.0)
    bootstrap = np.where(valid, bootstrap, 0.0)
    return dict(
        target=observed + bootstrap,
        observed_return=observed,
        bootstrap_return=bootstrap,
        observed_actions=endpoints - starts[:, None],
        censored=valid & terminal_before_endpoint & first_timeout[None],
    )
