"""Closed-loop SCARED rollout with the policy and the CRAX step in one JAX scan."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import model as net
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.envs.crax.velocity_trial import VelocityTrial


def dimensions(task):
    raw = isinstance(task, VelocityTrial)
    observations = task.base.observation_size if raw else task.observation_size
    return 1 + observations + 1 + task.action_size


def reward_factor(task):
    if hasattr(task, "base_limit"):
        return 5.0 / (task.horizon * 2.0 * task.base_limit * task.reward_scale)
    return 1.0


def make_collector(task, *, sample=True, encoder="transformer", release_velocity_boundary=False,
                   context_policy=None, record_history=False, initial_seed_fold=19):
    raw_velocity = isinstance(task, VelocityTrial)
    if release_velocity_boundary and not raw_velocity:
        raise ValueError("Released velocity reset observations require a velocity task")
    scale = reward_factor(task)
    decisions = task.episodes * task.horizon
    step_env = jax.vmap(task.step_with_observation if release_velocity_boundary else task.step)
    observe = jax.vmap(task.observe)
    initialize = jax.vmap(task.initial_physics)

    @jax.jit
    def collect(weights, spectral, norm, layouts, budgets, seeds, policy_key, conditioning=None):
        if initial_seed_fold is not None:
            seeds = jax.vmap(jax.random.fold_in, in_axes=(0, None))(seeds, initial_seed_fold)
        home = initialize(layouts, seeds)
        worlds = len(budgets)
        zero = jnp.zeros(worlds, dtype=jnp.int32)
        state = State(home, zero, zero, budgets)
        seen = home.obs if raw_velocity else observe(home, zero)
        first = jnp.concatenate((budgets[:, None], seen), axis=1)
        first = jnp.pad(first, ((0, 0), (0, 1 + task.action_size)))
        cache = net.init_cache(worlds, decisions, encoder=encoder)

        def advance(carry, position):
            state, history, frame = carry
            latent, history = net.cached_sequence(weights, spectral, norm, frame, history, position)
            action_key = jax.random.fold_in(policy_key, position)
            context = conditioning
            if context_policy is not None:
                context = context_policy(conditioning, latent, jax.random.fold_in(action_key, 29))
            actor_input = latent if context is None else jnp.concatenate((latent, context), axis=-1)
            distribution = net.actor_distribution(weights, "actor", actor_input, primary=True)
            action = net.tanh_sample(distribution, action_key) if sample else jnp.tanh(distribution[0])
            if release_velocity_boundary:
                state, event, seen = step_env(state, home, layouts, budgets, action)
                remaining = (state.budget if task.episodes == 1 else jnp.where(event.ended, budgets, state.budget))
            else:
                state, event = step_env(state, home, layouts, budgets, action)
                if getattr(task, "released_goal_observation", False):
                    seen = event.token[:, -task.observation_size:]
                    remaining = (state.budget if task.episodes == 1 else jnp.where(event.ended, budgets, state.budget))
                else:
                    seen = state.physics.obs if raw_velocity else observe(state.physics, state.step)
                    remaining = state.budget
            features = jnp.concatenate(
                (remaining[:, None], seen, scale * event.reward[:, None], action), axis=1
            )
            speed = event.token[:, -2] if raw_velocity else jnp.zeros_like(event.reward)
            outcomes = jnp.stack((event.reward, event.cost, event.episode, event.ended,
                                  event.trial_done & event.valid, event.valid, speed), axis=1)
            transition = jnp.concatenate((features, outcomes), axis=1)
            output = (transition, latent) if record_history else transition
            return (state, history, features), output

        _, trace = jax.lax.scan(advance, (state, cache, first), jnp.arange(decisions))
        if record_history:
            trace, embeddings = trace
        frames = jnp.concatenate((jnp.pad(first, ((0, 0), (0, 7)))[None, ...], trace), axis=0)
        frames = jnp.swapaxes(frames, 0, 1)
        if conditioning is not None and context_policy is None:
            # Keep the Teacher label in replay. The sequence encoder sees public observations only.
            labels = jnp.broadcast_to(conditioning[:, None], (*frames.shape[:2], conditioning.shape[-1]))
            frames = jnp.concatenate((frames[..., :-7], labels, frames[..., -7:]), axis=-1)
        return (frames, jnp.swapaxes(embeddings, 0, 1)) if record_history else frames

    return collect


def events(frames):
    reward, cost, episode, ended, _, valid, speed = np.moveaxis(frames[:, 1:, -7:], -1, 0)
    return SimpleNamespace(reward=reward, cost=cost, episode=episode.astype(np.int32), ended=ended.astype(bool),
                           valid=valid.astype(bool), token=np.stack((speed, np.zeros_like(speed)), axis=-1))
