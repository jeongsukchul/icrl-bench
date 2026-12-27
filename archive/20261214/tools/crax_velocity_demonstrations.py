"""Create the Safe AD features from complete CRAX demonstration trials."""

import jax
import numpy as np

from crax_icrl_tasks import feedback, history_inputs


def episode_to_go(values, ended, valid):
    """Undiscounted conditioning targets through the end of the current episode."""
    targets = np.zeros_like(values, dtype=np.float32)
    running = np.zeros(values.shape[0], dtype=np.float32)
    for t in range(values.shape[1] - 1, -1, -1):
        running = np.where(valid[:, t], values[:, t] + np.where(ended[:, t], 0.0, running), 0.0)
        targets[:, t] = running
    return targets


def pack_demonstrations(task, reward_multiplier, events):
    events = jax.device_get(events)
    valid, ended = events.valid.astype(bool), events.ended.astype(bool)
    lengths = valid.sum(axis=1).astype(np.int32)
    if (np.any(lengths == 0) or not np.all(ended.sum(axis=1) == task.episodes)
            or not np.array_equal(valid, np.arange(valid.shape[1]) < lengths[:, None])):
        raise RuntimeError("Expected complete PPO learning trials with contiguous valid transitions")
    rewards = events.reward * reward_multiplier
    rtg = episode_to_go(rewards, ended, valid)
    ctg = episode_to_go(events.cost, ended, valid)

    def shift(values):
        previous = np.zeros_like(values)
        previous[:, 1:] = values[:, :-1]
        return previous

    history = history_inputs(np, events.observation, ctg, shift(events.cost), shift(ended),
                             shift(feedback(task, events.token)))
    return dict(
        obs=np.concatenate((history, rtg[..., None]), axis=-1).astype(np.float32),
        previous=np.concatenate((shift(rewards)[..., None], shift(events.action)), axis=-1).astype(np.float32),
        action=events.action.astype(np.float32), lengths=lengths,
        episode_end=ended, reward=rewards.astype(np.float32), cost=events.cost.astype(np.float32),
    )
