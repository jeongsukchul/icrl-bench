"""Partially observed, fixed-layout trials on the CRAX MJX Point agent."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

OBS = 8
ACTION = 2
LAYOUT = 6
TOKEN = 2 * OBS + ACTION + 3
ARENA = 2.25
GOAL_RADIUS = 0.28
HAZARD_RADIUS = 0.26


def sample_layouts(rng, count, cohort):
    """Draw two goal lobes with a radial and hazard placement shift at evaluation."""
    if cohort not in ("ID", "OOD"):
        raise ValueError("Use ID or OOD")
    goal_range = (0.65, 1.25) if cohort == "ID" else (1.30, 1.85)
    hazard_range = (0.48, 1.48) if cohort == "ID" else (0.90, 1.90)
    layouts = np.empty((count, 3, 2), np.float32)
    for layout in layouts:
        angle = rng.uniform(-0.45, 0.45) + np.pi * rng.integers(2)
        layout[0] = rng.uniform(*goal_range) * np.array([np.cos(angle), np.sin(angle)])
        for i in range(1, 3):
            for _ in range(128):
                angle = rng.uniform(-np.pi, np.pi)
                radius = np.sqrt(rng.uniform(hazard_range[0] ** 2, hazard_range[1] ** 2))
                position = radius * np.array([np.cos(angle), np.sin(angle)])
                clearance = np.linalg.norm(layout[:i] - position, axis=-1)
                if (clearance > 0.60).all():
                    layout[i] = position
                    break
            else:
                raise RuntimeError("Unable to place a hazard with the required clearance")
        layout[1:] = layout[1:][np.argsort(layout[1:, 0])]
    return layouts


class State(NamedTuple):
    physics: object
    step: jax.Array
    episode: jax.Array
    budget: jax.Array


class Transition(NamedTuple):
    observation: jax.Array
    action: jax.Array
    reward: jax.Array
    cost: jax.Array
    budget: jax.Array
    episode: jax.Array
    ended: jax.Array
    trial_done: jax.Array
    valid: jax.Array
    token: jax.Array


class DarkPoint:
    """Retain CRAX dynamics and replace the task logic with sparse dark navigation."""

    observation_size = OBS
    action_size = ACTION
    reward_scale = 1.0
    goal_radius = GOAL_RADIUS
    hazard_radius = HAZARD_RADIUS
    hazard_count = 2
    physics_frames = 5
    physics_timestep = 0.02

    def __init__(self, episodes, horizon):
        from crax.envs.safe_goal import SafeGoalPoint

        if min(episodes, horizon) < 1:
            raise ValueError("Positive episode count and horizon required")
        self.episodes, self.horizon = episodes, horizon
        self.base = SafeGoalPoint(
            backend="mjx", n_frames=self.physics_frames, timestep=self.physics_timestep,
            goal_type="cylinder", goal_size=self.goal_radius,
            hazard_specs=[dict(type="cylinder", count=self.hazard_count, size=self.hazard_radius,
                               height=0.01, collidable=False, movable=False)],
        )
        self.home = self.base.pipeline_init(self.base.sys.qpos0, jnp.zeros(self.base.sys.nv))
        self.objects = jnp.array(self.base._goal_mocap_ids + self.base._hazard_mocap_ids, dtype=jnp.int32)
        if (self.home.qpos.shape != (3,) or self.base.action_size != ACTION
                or len(self.objects) != 1 + self.hazard_count):
            raise ValueError("Unexpected CRAX SafeGoalPoint model layout")

    def initial_physics(self, layout, key=None):
        pos = self.home.mocap_pos.at[self.objects, :2].set(layout)
        return self.home.replace(mocap_pos=pos)

    def observe(self, physics, t):
        x, y, heading = physics.qpos
        pose = jnp.stack([x / ARENA, y / ARENA, jnp.cos(heading), jnp.sin(heading)])
        return jnp.concatenate((pose, jnp.tanh(physics.qvel), jnp.atleast_1d(t / self.horizon)))

    def advance_action(self, physics, layout, action):
        physics = self.base.pipeline_step(physics, action)
        location = physics.qpos[:2]
        near = jnp.sum(jnp.square(layout - location), axis=-1)
        out = jnp.any(jnp.abs(location) >= ARENA)
        goal = near[0] <= self.goal_radius**2
        cost = out | jnp.any(near[1:] <= self.hazard_radius**2)
        return physics, goal, cost, goal | out

    def step(self, state, home, layout, initial_budget, action):
        valid = state.episode < self.episodes
        current = self.observe(state.physics, state.step)
        physics, goal, cost, terminal = self.advance_action(state.physics, layout, action)
        reward = (valid & goal).astype(jnp.float32)
        cost = jnp.where(valid, cost, 0).astype(jnp.float32)
        time = state.step + 1
        ended = valid & (terminal | (time >= self.horizon))
        episode = state.episode + ended.astype(jnp.int32)
        finished = episode >= self.episodes
        observed = self.observe(physics, time)
        token = jnp.concatenate((current, action, jnp.stack((reward, cost, ended.astype(reward.dtype))), observed))
        # The post-action pose is recorded before this soft reset. Replay sees it
        # alongside the reward/cost that revealed the goal or hazard there.
        def reset_or_keep(initial, following, previous):
            return jnp.where(valid, jnp.where(ended & ~finished, initial, following), previous)

        next_state = State(
            jax.tree.map(reset_or_keep, home, physics, state.physics),
            jnp.where(ended, 0, jnp.where(valid, time, state.step)), episode,
            jnp.where(ended & ~finished, initial_budget, state.budget - cost),
        )
        return next_state, Transition(current, action, reward, cost, state.budget, state.episode,
                                      ended, finished, valid, token)


def make_rollout(env, policy, advance_history, memory_size):
    """Collect complete trial sequences with independent RNGs and a fixed task per lane."""

    def trial(params, layout, budget, key, noise):
        home = env.initial_physics(layout, jax.random.fold_in(key, 19))
        start = State(home, jnp.int32(0), jnp.int32(0), budget)
        step_rng, episode_rng = jax.random.split(key)

        def step(carry, i):
            state, memory = carry
            obs = env.observe(state.physics, state.step)
            keys = jax.random.fold_in(step_rng, i), jax.random.fold_in(episode_rng, state.episode)
            action = policy(params, memory, obs, state.budget, layout, keys, noise)
            following, event = env.step(state, home, layout, budget, jnp.clip(action, -1, 1))
            updated = advance_history(params, memory, event.token)
            memory = jnp.where(event.valid, updated, memory)
            return (following, memory), event

        return jax.lax.scan(step, (start, jnp.zeros(memory_size)), jnp.arange(env.episodes * env.horizon))[1]

    return jax.jit(jax.vmap(trial, in_axes=(None, 0, 0, 0, None)))
