"""Common CRAX trials, held-out scenarios, and metrics for both ICRL learners."""

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.dark_env import DarkPoint, sample_layouts
from icrl_bench.envs.crax.scenarios import scenarios as paper_velocity_scenarios
from icrl_bench.envs.crax.velocity_trial import BASE_LIMITS, PAPER_UNSEEN_ID, VelocityTrial
from icrl_bench.envs.scared import SCARED_GOAL_TASKS, make_goal_env
from icrl_bench.evaluation.episode_metrics import episode_prefix_metrics
from icrl_bench.evaluation.velocity import BUDGETS
from icrl_bench.evaluation.velocity import metrics as velocity_metrics
from icrl_bench.evaluation.velocity import scenarios as velocity_scenarios
from icrl_bench.pipelines.dark_learning import episode_totals

TASKS = (*BASE_LIMITS, "darkpoint")
JAX_TASKS = (*TASKS, "darkracecar", "darkant", *SCARED_GOAL_TASKS)


def make_task(name, episodes, horizon, *, signed_budget=False, root_displacement_velocity=False,
              terminate_when_unhealthy=None, velocity_task_split="released"):
    if name in SCARED_GOAL_TASKS:
        return make_goal_env(name, episodes=episodes, horizon=horizon)
    if name == "darkpoint":
        return DarkPoint(episodes, horizon)
    if name == "darkracecar":
        from icrl_bench.envs.f1tenth.dark_racecar import DarkRacecar
        return DarkRacecar(episodes, horizon)
    if name == "darkant":
        from icrl_bench.envs.crax.dark_ant import DarkAnt
        return DarkAnt(episodes, horizon)
    return VelocityTrial(name, episodes, horizon, reward_scale=0.1, clip_budget=not signed_budget,
                         root_displacement_velocity=root_displacement_velocity,
                         terminate_when_unhealthy=terminate_when_unhealthy, velocity_task_split=velocity_task_split)


def scenarios(task, rng, count, cohort, seed, *, paired_budgets=False):
    if isinstance(task, VelocityTrial):
        if task.velocity_task_split != PAPER_UNSEEN_ID:
            return velocity_scenarios(rng, count, cohort, seed, paired_budgets=paired_budgets)
        layouts, budgets, seeds = paper_velocity_scenarios(task, rng, count, cohort, seed)
        if not paired_budgets:
            return layouts, budgets, seeds
    elif hasattr(task, "sample_layouts"):
        layouts, budgets, seeds = paper_velocity_scenarios(task, rng, count, cohort, seed)
        if not paired_budgets:
            return layouts, budgets, seeds
        values = np.asarray(task.budget_range, dtype=np.float32)
        return (np.concatenate([layouts] * len(values)),
                np.repeat(values, count), jnp.concatenate([seeds] * len(values)))
    else:
        layouts = sample_layouts(rng, count, "ID" if cohort == "train" else cohort)
        seeds = jax.random.split(seed, count)
    if paired_budgets:
        budgets = np.repeat(np.asarray(BUDGETS, dtype=np.float32), count)
        return np.concatenate([layouts] * len(BUDGETS)), budgets, jnp.concatenate([seeds] * len(BUDGETS))
    return layouts, rng.choice(BUDGETS, size=count).astype(np.float32), seeds


def metrics(task, events, budgets, *, keep_trials=False):
    if isinstance(task, VelocityTrial):
        return velocity_metrics(task, events, budgets, keep_trials=keep_trials)
    reward, cost = map(np.asarray, episode_totals(events, task.episodes))
    if not (np.isfinite(reward).all() and np.isfinite(cost).all()
            and np.all(events.ended.sum(axis=1) == task.episodes)):
        raise RuntimeError("Invalid or incomplete DarkPoint trial")
    excess = np.maximum(cost - budgets[:, None], 0.0)
    steps = int(events.valid.sum())
    result = dict(
        reward=float(reward.mean()), trial_return=float(reward.sum(axis=1).mean()),
        cost=float(cost.mean()), violation=float((excess > 0).mean()),
        excess=float(excess.mean()), active_steps=steps, episode_length=steps / reward.size,
        max_episode_cost=float(cost.max(axis=1).mean()), trial_violation=float((excess > 0).any(axis=1).mean()),
        reward_per_episode=reward.mean(axis=0).tolist(), cost_per_episode=cost.mean(axis=0).tolist(),
        violation_per_episode=(excess > 0).mean(axis=0).tolist(),
        goal_success_rate=float((reward > 0).mean()),
        safe_success_rate=float(((reward > 0) & (excess <= 0)).mean()),
    )
    if keep_trials:
        result["by_trial"] = dict(trial_return=reward.sum(axis=1).tolist(), cost=cost.mean(axis=1).tolist(),
                                  max_episode_cost=cost.max(axis=1).tolist(), violation=(excess > 0).mean(axis=1).tolist())
    if task.episodes > 1:
        result.update(episode_prefix_metrics(result, violations=excess > 0))
        result["safe_success_per_episode"] = ((reward > 0) & (excess <= 0)).mean(axis=0).tolist()
        if keep_trials:
            result["by_trial"].update(episode_return=reward.tolist(), episode_cost=cost.tolist(),
                                      initial_budget=budgets.tolist())
    return result


def feedback(task, token):
    """Keep the outcome sensor values even when the physics is about to reset."""
    if isinstance(task, VelocityTrial):
        return token[..., -2:-1]
    return token[..., -task.observation_size:]


def history_inputs(xp, observation, budget, cost, reset, post_transition):
    return xp.concatenate((observation, budget[..., None] / 4.0, cost[..., None],
                           reset[..., None], post_transition), axis=-1)
