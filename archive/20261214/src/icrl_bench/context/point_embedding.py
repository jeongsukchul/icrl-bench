"""Causal goal memory and finite-horizon labels for the native Point trials."""

import numpy as np

GOAL_MEMORY_SIZE = 3
HORIZONS = (8, 16)
ARENA_DIAMETER = 3.0


def point_xy(observation):
    """The public observation ends with planar position and a 3×3 orientation."""
    return observation[..., -11:-9]


def goal_memory_features(known, hit_position, current_position):
    """An observed goal event and its relative position, in policy input units."""
    relative = np.clip((hit_position - current_position) / ARENA_DIAMETER, -1., 1.)
    relative = np.where(known[..., None], relative, 0.)
    return np.concatenate((known[..., None], relative), axis=-1).astype(np.float32)


def recorded_goal_memory(trial):
    """Construct the same memory from past public observations in a saved trial."""
    own, teacher = trial.student, trial.teacher
    if np.any(teacher.valid & (teacher.reward > 0) & ~teacher.ended):
        raise ValueError("Point expert episodes must end on the goal event")
    time = np.arange(own.valid.shape[1])[None, :]
    hit = own.valid & (own.reward > 0)
    last = np.maximum.accumulate(np.where(hit, time, -1), axis=1)
    last = np.pad(last[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    # A transition stores the next public observation immediately before its end flag.
    observed_hit = point_xy(trial.token[..., -(own.observation.shape[-1] + 1):-1])
    remembered = np.take_along_axis(observed_hit, last.clip(min=0)[..., None], axis=1)
    observation = np.where(teacher.valid[..., None], teacher.observation, own.observation)
    current = point_xy(observation)
    reset = np.pad((own.ended | teacher.ended)[:, :-1], ((0, 0), (1, 0)))
    # The released wrapper reports the terminal observation after soft-resetting physics.
    # Every inner episode starts at the initial observable position in this task.
    current = np.where(reset[..., None], current[:, :1], current)
    return goal_memory_features(last >= 0, remembered, current)


def future_targets(steps):
    """Goal occurrence and cumulative cost under the recorded continuation."""
    valid = steps.valid
    goal, cost = [], []
    for horizon in HORIZONS:
        reached = (steps.reward > 0) & valid
        cumulative_cost = np.where(valid, steps.cost, 0.).astype(np.float32)
        for offset in range(1, min(horizon, steps.valid.shape[1])):
            same = (valid[:, :-offset] & valid[:, offset:] &
                    (steps.episode[:, :-offset] == steps.episode[:, offset:]))
            reached[:, :-offset] |= same & (steps.reward[:, offset:] > 0)
            cumulative_cost[:, :-offset] += np.where(same, steps.cost[:, offset:], 0.)
        goal.append(reached)
        cost.append(cumulative_cost)
    return np.stack(goal, axis=-1).astype(np.float32), np.stack(cost, axis=-1)
