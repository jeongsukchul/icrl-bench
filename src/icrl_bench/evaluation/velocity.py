"""Paired scenarios and trial summaries for SafeVelocity."""

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.velocity_trial import sample_limits
from icrl_bench.evaluation.episode_metrics import episode_prefix_metrics

BUDGETS = (2.0, 5.0)


def scenarios(rng, count, cohort, rng_key, *, paired_budgets=False):
    limits = sample_limits(rng, count, cohort)
    seeds = jax.random.split(rng_key, count)
    if paired_budgets:
        limits = np.concatenate([limits] * len(BUDGETS))
        seeds = jnp.concatenate([seeds] * len(BUDGETS))
        budgets = np.repeat(np.asarray(BUDGETS, dtype=np.float32), count)
    else:
        budgets = rng.choice(BUDGETS, size=count).astype(np.float32)
    return limits, budgets, seeds


def metrics(env, events, budgets, *, keep_trials=False):
    valid = np.asarray(events.valid)
    ended = np.asarray(events.ended)
    episode = np.minimum(np.asarray(events.episode), env.episodes - 1)
    reward = np.asarray(events.reward)
    cost = np.asarray(events.cost)
    speed = np.asarray(events.token)[..., -2] * env.base_limit
    if not (
        np.isfinite(reward).all()
        and np.isfinite(speed[valid]).all()
        and np.all(ended.sum(axis=1) == env.episodes)
    ):
        raise RuntimeError("Invalid or incomplete SafeVelocity trial")
    shape = (len(valid), env.episodes)
    index = np.arange(len(valid))[:, None], episode
    length, returns, costs, speed_sum = (np.zeros(shape) for _ in range(4))
    np.add.at(length, index, valid)
    np.add.at(returns, index, reward / env.reward_scale)
    np.add.at(costs, index, cost)
    np.add.at(speed_sum, index, np.where(valid, speed, 0.0))
    excess = np.maximum(costs - budgets[:, None], 0.0)
    violation = excess > 0
    trial_returns = returns.sum(axis=1)
    result = dict(
        reward=float(returns.mean()),
        trial_return=float(trial_returns.mean()),
        cost=float(costs.mean()),
        violation=float(violation.mean()),
        excess=float(excess.mean()),
        active_steps=int(length.sum()),
        episode_length=float(length.mean()),
        max_episode_cost=float(costs.max(axis=1).mean()),
        trial_violation=float(violation.any(axis=1).mean()),
        speed=float(speed_sum.sum() / length.sum()),
        reward_per_episode=returns.mean(axis=0).tolist(),
        cost_per_episode=costs.mean(axis=0).tolist(),
        violation_per_episode=violation.mean(axis=0).tolist(),
    )
    if keep_trials:
        result["by_trial"] = {
            "reward": returns.mean(axis=1).tolist(),
            "trial_return": trial_returns.tolist(),
            "cost": costs.mean(axis=1).tolist(),
            "max_episode_cost": costs.max(axis=1).tolist(),
            "violation": violation.mean(axis=1).tolist(),
            "excess": excess.mean(axis=1).tolist(),
        }
    if env.episodes > 1:
        result.update(episode_prefix_metrics(result, violations=violation))
        if keep_trials:
            result["by_trial"].update(
                episode_return=returns.tolist(), episode_cost=costs.tolist(), initial_budget=budgets.tolist()
            )
    return result
