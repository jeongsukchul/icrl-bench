"""Safe in-context actor–critic and frozen-Teacher adaptation for CRAX DarkPoint."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from icrl_bench.envs.crax.dark_env import ACTION, ARENA, LAYOUT, OBS, Transition

MEMORY = 64
LATENT = 8
REWARD_DISCOUNT = 0.99
BUDGET_SCALE = 4.0
POLYAK = 0.005


class MLP(nn.Module):
    outputs: int
    widths: tuple[int, ...] = (128, 128)

    @nn.compact
    def __call__(self, x):
        for width in self.widths:
            x = nn.elu(nn.Dense(width)(x))
        return nn.Dense(self.outputs)(x)


RECURRENT = nn.GRUCell(MEMORY)
WORLD = MLP(LATENT, (64, 64))
ADAPTER = MLP(LATENT, (64, 64))
ACTOR = MLP(ACTION)
VALUE = MLP(1)
SIGNALS = MLP(4)


class Batch(NamedTuple):
    layout: jax.Array
    initial_budget: jax.Array
    events: Transition


class Replay:
    """A ring of complete trials. Episode masks and recurrent prefixes stay aligned."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.storage = None
        self.count = self.cursor = 0

    def append(self, batch):
        data = jax.device_get(batch)
        n = len(data.layout)
        if n > self.capacity:
            raise ValueError("A collection batch must fit into replay")
        if self.storage is None:
            self.storage = jax.tree.map(lambda x: np.empty((self.capacity, *x.shape[1:]), x.dtype), data)
        ids = (self.cursor + np.arange(n)) % self.capacity

        def assign(dst, src):
            dst[ids] = src

        jax.tree.map(assign, self.storage, data)
        self.count = min(self.count + n, self.capacity)
        self.cursor = (self.cursor + n) % self.capacity

    def sample(self, rng, size):
        ids = rng.integers(0, self.count, size)
        return jax.tree.map(lambda x: x[ids], self.storage)


def episode_totals(events, episodes):
    by_episode = jax.nn.one_hot(events.episode, episodes) * events.valid[..., None]
    return jnp.einsum("btk,bt->bk", by_episode, events.reward), jnp.einsum("btk,bt->bk", by_episode, events.cost)


def prefix_states(weights, tokens, valid):
    """The representation at t contains only completed transitions before t."""

    def advance(memory, row):
        token, valid_step = row
        updated, _ = RECURRENT.apply(weights, memory, token)
        return jnp.where(valid_step[:, None], updated, memory), memory

    _, history = jax.lax.scan(
        advance, jnp.zeros((len(tokens), MEMORY)), (jnp.swapaxes(tokens, 0, 1), valid.T)
    )
    return jnp.swapaxes(history, 0, 1)


def world_encoding(parameters, layout):
    normalized = layout.reshape(*layout.shape[:-2], LAYOUT) / ARENA
    return jnp.tanh(WORLD.apply(parameters, normalized))


def features(observation, budget, z):
    return jnp.concatenate((observation, budget[..., None] / BUDGET_SCALE, z), axis=-1)


def act(actor, representation, network=ACTOR):
    return jnp.tanh(network.apply(actor, representation))


def value(critic, representation, action, *, cost=False):
    result = VALUE.apply(critic, jnp.concatenate((representation, action), axis=-1))[..., 0]
    return jax.nn.softplus(result) if cost else result


def explore(action, keys, noise):
    """Use identical history-independent exploration for the two training arms."""
    step, episode = keys
    choose, excite = jax.random.split(episode)
    signed = jax.random.uniform(excite, (2,), minval=-1.0, maxval=1.0)
    thrust = jnp.where(signed[0] >= 0, 0.8, -0.8)
    probe = jnp.stack((thrust, 0.12 * signed[1]))
    random_episode = jax.random.uniform(choose) < 0.25 * noise
    noisy = action + 0.35 * noise * jax.random.normal(step, action.shape)
    return jnp.where(random_episode, probe, noisy)


def goal_tracking(params, memory, obs, budget, layout, keys, noise):
    """Privileged demonstration controller used to initialize the Teacher."""
    displacement = layout[0] - ARENA * obs[:2]
    length = jnp.linalg.norm(displacement)
    forward = obs[2:4]
    longitudinal = jnp.dot(displacement, forward)
    lateral = forward[0] * displacement[1] - forward[1] * displacement[0]
    direction = jnp.where(longitudinal >= 0, 1.0, -1.0)
    error = jnp.arctan2(direction * lateral, direction * longitudinal)
    thrust = direction * jnp.clip(2 * length, 0.16, 0.80) * (jnp.abs(longitudinal) / jnp.maximum(length, 1e-5))
    return jnp.stack((thrust, jnp.clip(0.8 * error, -1, 1)))


def imitate_teacher(params, demonstration):
    event = demonstration.events
    latent = world_encoding(params["history"], demonstration.layout)
    z = jnp.broadcast_to(latent[:, None], (*event.observation.shape[:2], LATENT))
    commands = act(params["actor"], features(event.observation, event.budget, z))
    return weighted_mean(jnp.square(commands - event.action).mean(axis=-1), event.valid)


def nominal_context(adapter, memory, observation):
    return jnp.tanh(ADAPTER.apply(adapter, jnp.concatenate((memory, observation), axis=-1)))


def advance_student(parameters, memory, token):
    return RECURRENT.apply(parameters["history"], memory, token)[0]


def weighted_mean(values, valid):
    return jnp.sum(jnp.where(valid, values, 0.0)) / jnp.maximum(jnp.sum(valid), 1)


class LearningState(NamedTuple):
    parameters: dict
    targets: dict
    optimizer: object
    lagrange: jax.Array


class ActorCritic:
    """DDPG update with SCARED's episode-specific cost mask and a shared dual."""

    def __init__(self, episodes, *, privileged, learning_rate=3e-4, dual_rate=0.02,
                 observation_size=OBS, action_size=ACTION, context_size=LAYOUT,
                 encode_world=world_encoding, exploration=explore, cost_scale=1.0):
        self.episodes, self.privileged, self.dual_rate = episodes, privileged, dual_rate
        self.memory_size = 0 if privileged else MEMORY
        self.observation_size, self.context_size = observation_size, context_size
        self.token_size = 2 * observation_size + action_size + 3
        self.actor = MLP(action_size)
        self.encode_world, self.exploration, self.cost_scale = encode_world, exploration, cost_scale
        self.optimizer = optax.chain(optax.clip_by_global_norm(10), optax.adam(learning_rate))
        self.update = jax.jit(self._update)

    def init(self, key):
        context, actor, reward, cost = jax.random.split(key, 4)
        ctx_width = LATENT if self.privileged else MEMORY
        ctx = (WORLD.init(context, jnp.zeros(self.context_size)) if self.privileged else
               RECURRENT.init(context, jnp.zeros(MEMORY), jnp.zeros(self.token_size)))
        rep = jnp.zeros(self.observation_size + 1 + ctx_width)
        state_action = jnp.zeros(rep.size + self.actor.outputs)
        params = {
            "history": ctx, "actor": self.actor.init(actor, rep),
            "reward": VALUE.init(reward, state_action), "cost": VALUE.init(cost, state_action),
        }
        return LearningState(params, params, self.optimizer.init(params), jnp.float32(0.0))

    def behavior(self, parameters, memory, observation, budget, layout, keys, noise):
        z = self.encode_world(parameters["history"], layout) if self.privileged else memory
        return self.exploration(self.action(parameters["actor"], features(observation, budget, z)), keys, noise)

    def action(self, parameters, representation):
        return act(parameters, representation, self.actor)

    def advance(self, parameters, memory, token):
        return memory if self.privileged else advance_student(parameters, memory, token)

    def representations(self, params, batch):
        event = batch.events
        if self.privileged:
            latent = self.encode_world(params["history"], batch.layout)
            z = jnp.broadcast_to(latent[:, None], (*event.observation.shape[:2], LATENT))
        else:
            z = prefix_states(params["history"], event.token, event.valid)
        return features(event.observation, event.budget, z)

    def _update(self, state, batch, demonstration=None, constraint_strength=1.0):
        event = batch.events
        _, episode_cost = episode_totals(event, self.episodes)
        violation = episode_cost - batch.initial_budget[:, None]
        penalized = jnp.take_along_axis(violation, jnp.minimum(event.episode, self.episodes - 1), axis=1) > 0
        target = self.representations(state.targets, batch)
        next_rep = jnp.concatenate((target[:, 1:], target[:, -1:]), axis=1)
        next_action = self.action(state.targets["actor"], next_rep)
        reward_target = event.reward + REWARD_DISCOUNT * (~event.trial_done) * value(
            state.targets["reward"], next_rep, next_action
        )
        # Reward can credit a probe across a soft reset. The cost constraint
        # and remaining budget apply within each episode.
        cost_target = self.cost_scale * event.cost + (~event.ended) * value(
            state.targets["cost"], next_rep, next_action, cost=True
        )

        def loss(params):
            rep = self.representations(params, batch)
            predicted_reward = value(params["reward"], rep, event.action)
            predicted_cost = value(params["cost"], rep, event.action, cost=True)
            td_reward = weighted_mean((predicted_reward - reward_target) ** 2, event.valid)
            td_cost = weighted_mean((predicted_cost - cost_target) ** 2, event.valid)
            choice = self.action(params["actor"], rep)
            action_rep = jax.lax.stop_gradient(rep)
            q_r = value(jax.lax.stop_gradient(params["reward"]), action_rep, choice)
            q_c = value(jax.lax.stop_gradient(params["cost"]), action_rep, choice, cost=True)
            policy = weighted_mean(-q_r + constraint_strength * state.lagrange * penalized * q_c, event.valid)
            if demonstration is not None:
                policy += 10.0 * imitate_teacher(params, demonstration)
            return td_reward + td_cost + policy, (td_reward, td_cost, policy)

        (total, losses), grads = jax.value_and_grad(loss, has_aux=True)(state.parameters)
        changes, optimizer = self.optimizer.update(grads, state.optimizer, state.parameters)
        params = optax.apply_updates(state.parameters, changes)
        targets = optax.incremental_update(params, state.targets, POLYAK)
        lagrange = jnp.maximum(0.0, state.lagrange + constraint_strength * self.dual_rate * violation.max(axis=1).mean())
        return LearningState(params, targets, optimizer, lagrange), (total, *losses, lagrange)
