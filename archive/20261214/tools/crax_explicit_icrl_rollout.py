"""JAX collection of Student prefixes and frozen privileged Teacher continuations."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from crax_scared_jax_rollout import reward_factor
from crax_scared_tasks import ReleasedDarkPoint
from icrl_bench.imitation import explicit_icrl as student
from icrl_bench.learners.scared import model as net
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.pipelines.dark_learning import ActorCritic, features
from icrl_bench.learners.ppo.velocity_ppo import PpoVelocityTeacher
from icrl_bench.envs.crax.velocity_trial import VelocityTrial


class Branch(NamedTuple):
    state: State
    observation: jax.Array
    frame: jax.Array | None
    cache: object
    live: jax.Array


class Carry(NamedTuple):
    state: State
    observation: jax.Array
    token: jax.Array
    history: object
    latent: jax.Array
    block: jax.Array
    teacher_frame: jax.Array | None
    teacher_prefix: object
    teacher_branch: Branch | None


def select_rows(mask, selected, previous):
    return jax.tree.map(lambda a, b: jnp.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
                        selected, previous)


def make_rollout(task, block_steps, *, teacher_mode=None, record_latent=False):
    if hasattr(task, "make_collector"):
        return task.make_collector(block_steps, teacher_mode=teacher_mode, record_latent=record_latent)
    velocity = isinstance(task, VelocityTrial)
    released_point = isinstance(task, ReleasedDarkPoint)
    scared_teacher = teacher_mode == "scared"
    ppo_teacher = PpoVelocityTeacher(task, cost_scale=1.0) if teacher_mode == "ppo" else None
    point_teacher = ActorCritic(task.episodes, privileged=True) if teacher_mode == "point" else None
    decisions = task.episodes * task.horizon
    action_size = task.action_size
    scale = reward_factor(task)
    init_env = jax.vmap(task.initial_physics)
    observe = jax.vmap(task.observe)
    step_env = jax.vmap(task.step_with_observation if velocity else task.step)

    def teacher_input(budget, observation, reward, action):
        return jnp.concatenate((budget[:, None], observation, scale * reward[:, None], action), axis=-1)

    @jax.jit
    def collect(model, layouts, budgets, reset_keys, policy_key, active_episodes, teacher=None, context=None):
        home = init_env(layouts, jax.vmap(jax.random.fold_in, in_axes=(0, None))(reset_keys, 19))
        worlds = budgets.size
        zeros = jnp.zeros(worlds)
        indices = jnp.zeros(worlds, dtype=jnp.int32)
        flags = jnp.zeros(worlds, dtype=bool)
        zero_action = jnp.zeros((worlds, action_size))
        state = State(home, indices, indices, budgets)
        observation = home.obs if velocity else observe(home, indices)
        bos = jnp.zeros((worlds, student.token_size(observation.shape[-1], action_size)))
        encoder = model["params"]["encoder"]
        implicit = "latent" not in model["params"]
        width = net.WIDTH if implicit else model["params"]["latent"]["params"]["bias"].size
        latent = jnp.zeros((worlds, width))
        history = net.init_cache(worlds, decisions)
        teacher_prefix = net.init_cache(worlds, decisions) if scared_teacher else None
        frame = teacher_input(budgets, observation, zeros, zero_action) if scared_teacher else None
        branch = (Branch(state, observation, frame, teacher_prefix, flags)
                  if teacher_mode is not None else None)
        initial = Carry(state, observation, bos, history, latent, indices, frame, teacher_prefix, branch)
        empty = student.Step(jnp.zeros_like(observation), zeros, zero_action, zeros, zeros,
                             indices, flags, flags, zeros)
        padding = student.Trial(empty, empty if branch is not None else None, bos, indices,
                                latent if record_latent else None)

        def advance_env(source, seen, action, live):
            masked = source._replace(episode=jnp.where(live, source.episode, task.episodes))
            advanced = step_env(masked, home, layouts, budgets, action)
            following, event = advanced[:2]
            if velocity:
                post = advanced[2]
                next_seen = post  # Released SCARED exposes the terminal frame at the soft reset.
                speed = event.token[:, -2]
            else:
                post = event.token[:, -observation.shape[-1]:]
                next_seen = post if released_point else observe(following.physics, following.step)
                speed = zeros
            following = select_rows(live, following, source)
            step = student.Step(seen, source.budget, action, event.reward, event.cost,
                                event.episode, event.ended, event.valid, speed)
            return following, step, post, next_seen

        def teacher_step(carry, position, boundary, active, rng):
            fresh = Branch(carry.state, carry.observation, carry.teacher_frame, carry.teacher_prefix, active)
            current = select_rows(boundary, fresh, carry.teacher_branch)
            live = current.live & active
            cache, prefix = current.cache, carry.teacher_prefix
            if scared_teacher:
                args = teacher["params"], teacher["spectral"], teacher["input_norm"]
                encoded, cache = net.cached_sequence(*args, current.frame, cache, position)
                _, prefix = net.cached_sequence(*args, carry.teacher_frame, prefix, position)
                conditioned = jnp.concatenate((encoded, context), axis=-1)
                distribution = net.actor_distribution(args[0], "actor", conditioned, primary=True)
                action = net.tanh_sample(distribution, rng)
            elif ppo_teacher is not None:
                observations = observe(current.state.physics, current.state.step)
                representation = features(observations, current.state.budget, context)
                action = ppo_teacher.action(teacher["actor"], representation, rng)
            else:
                keys = jax.random.split(rng, worlds)

                def expert(obs, budget, layout, key):
                    return point_teacher.behavior(teacher, jnp.zeros(0), obs, budget, layout,
                                                  (key, key), 0.0)

                action = jnp.clip(jax.vmap(expert)(current.observation, current.state.budget, layouts, keys), -1, 1)
            following, event, _, seen = advance_env(current.state, current.observation, action, live)
            frame = teacher_input(following.budget, seen, event.reward, action) if scared_teacher else None
            return Branch(following, seen, frame, cache, live & ~event.ended), prefix, event

        def advance(carry, position, active):
            boundary = active & (carry.state.step % block_steps == 0)
            encoded, history = net.cached_sequence(encoder, model["spectral"], model["norm"],
                                                   carry.token, carry.history, position)
            refresh = active if implicit else boundary
            latent = jnp.where(refresh[:, None], student.project(model["params"], encoded), carry.latent)
            block = jnp.where(boundary, position, carry.block)
            rng = jax.random.fold_in(policy_key, position)
            distribution = student.actor(model["params"], carry.observation, carry.state.budget, latent, action_size)
            action = net.tanh_sample(distribution, rng)
            state, event, post, seen = advance_env(carry.state, carry.observation, action, active)
            token = jnp.concatenate((event.observation, event.budget[:, None], event.action,
                                     jnp.stack((event.reward, event.cost), axis=-1), post,
                                     event.ended[:, None]), axis=-1)
            token = jnp.where(active[:, None], token, bos)
            if teacher_mode is None:
                guide, branch, prefix, frame = None, None, None, None
            else:
                branch, prefix, guide = teacher_step(carry, position, boundary, active, jax.random.fold_in(rng, 1))
                frame = teacher_input(state.budget, seen, event.reward, action) if scared_teacher else None
            following = Carry(state, seen, token, history, latent, block, frame, prefix, branch)
            return following, student.Trial(event, guide, token, block, latent if record_latent else None)

        def step(carry, position):
            active = carry.state.episode < active_episodes
            return jax.lax.cond(jnp.any(active), lambda: advance(carry, position, active), lambda: (carry, padding))

        _, traces = jax.lax.scan(step, initial, jnp.arange(decisions))
        return jax.tree.map(lambda value: value.swapaxes(0, 1), traces)

    return collect
