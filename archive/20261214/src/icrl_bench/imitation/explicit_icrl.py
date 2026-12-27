"""History-only Student latents and privileged action distillation."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax.core import unfreeze

from icrl_bench.learners.scared import model as history_model
from icrl_bench.pipelines.dark_learning import MLP, weighted_mean


class Step(NamedTuple):
    observation: jax.Array
    budget: jax.Array
    action: jax.Array
    reward: jax.Array
    cost: jax.Array
    episode: jax.Array
    ended: jax.Array
    valid: jax.Array
    speed: jax.Array


class Trial(NamedTuple):
    student: Step
    teacher: Step | None
    token: jax.Array
    block: jax.Array
    latent: jax.Array | None = None


def token_size(observations, actions):
    return 2 * observations + actions + 4


def initial_model(key, observations, actions, latent_size):
    keys = jax.random.split(key, 4)
    size = token_size(observations, actions)
    weights, spectral = history_model.initial_weights(keys[0], size, actions)
    encoder = {name: value for name, value in weights.items()
               if name.startswith(("tstep_encoder.", "traj_encoder."))}
    inputs = jnp.zeros(observations + 1 + (latent_size or history_model.WIDTH))
    width = history_model.WIDTH
    actor_params = unfreeze(MLP(2 * actions, (width, width)).init(keys[2], inputs))
    output = actor_params["params"]["Dense_2"]
    output["kernel"] = jnp.zeros_like(output["kernel"])
    # A roughly 0.6 action standard deviation gives usable initial on-policy prefixes.
    output["bias"] = jnp.concatenate((jnp.zeros(actions), jnp.full(actions, math.atanh(1.0 / 3.5))))
    params = {"encoder": encoder, "actor": actor_params}
    if latent_size:
        params["latent"] = nn.Dense(latent_size).init(keys[1], jnp.zeros(history_model.WIDTH))
        params["predictor"] = MLP(2).init(keys[3], jnp.zeros(inputs.size + actions))
    return {"params": params, "spectral": spectral,
            "norm": {"mu": jnp.zeros(size), "nu": jnp.ones(size)}}


def project(params, history):
    if "latent" not in params:
        return history
    size = params["latent"]["params"]["bias"].size
    return jnp.tanh(nn.Dense(size).apply(params["latent"], history))


def actor(params, observation, budget, z, action_size):
    inputs = jnp.concatenate((observation, budget[..., None], z), axis=-1)
    width = params["actor"]["params"]["Dense_0"]["bias"].size
    outputs = MLP(2 * action_size, (width, width)).apply(params["actor"], inputs)
    mean, log_scale = jnp.split(outputs, 2, axis=-1)
    return mean, -5.0 + 3.5 * (1.0 + jnp.tanh(log_scale))


def branch_history(params, spectral, norm, prefix, trial):
    """A Teacher query reads the Student prefix and its own earlier suffix steps."""
    guide = trial.teacher
    token = jnp.concatenate((guide.observation[:, :-1], guide.budget[:, :-1, None], guide.action[:, :-1],
                             guide.reward[:, :-1, None], guide.cost[:, :-1, None], guide.observation[:, 1:],
                             guide.ended[:, :-1, None]), axis=-1)
    token = jnp.pad(token, ((0, 0), (1, 0), (0, 0)))
    time = jnp.arange(prefix.shape[1])
    block = trial.block[..., None]
    causal = time[None, :] <= time[:, None]
    no_teacher = jnp.zeros_like(causal)
    student_queries = jnp.broadcast_to(jnp.concatenate((causal, no_teacher), axis=-1),
                                       (*trial.block.shape, 2 * len(time)))
    teacher_keys = causal & (time > block) & (trial.block[:, None, :] == block)
    teacher_queries = jnp.concatenate((causal & (time <= block), teacher_keys), axis=-1)
    mask = jnp.concatenate((student_queries, teacher_queries), axis=1)[:, None]
    hidden = history_model.sequence(params["encoder"], spectral, norm, jnp.concatenate((prefix, token), axis=1),
                                    positions=jnp.tile(time, 2), mask=mask)
    student_h, teacher_h = jnp.split(hidden, 2, axis=1)
    return jnp.where((time == trial.block)[..., None], student_h, teacher_h)


def loss(params, spectral, norm, trial, reward_mean, reward_std, reward_weight, cost_weight, cost_divisor=1):
    # Prediction at position t can encode only transitions strictly before t.
    prefix = jnp.pad(trial.token[:, :-1], ((0, 0), (1, 0), (0, 0)))
    implicit = "latent" not in params
    if implicit:
        z = branch_history(params, spectral, norm, prefix, trial)
    else:
        hidden = history_model.sequence(params["encoder"], spectral, norm, prefix)
        states = jnp.take_along_axis(hidden, trial.block[..., None], axis=1)
        z = project(params, states)
    guide, own = trial.teacher, trial.student
    distribution = actor(params, guide.observation, guide.budget, z, guide.action.shape[-1])
    bc = -weighted_mean(history_model.log_prob(distribution, guide.action), guide.valid)
    error = jnp.abs(jnp.tanh(distribution[0]) - guide.action).mean(axis=-1)
    metrics = dict(bc_nll=bc, action_mae=weighted_mean(error, guide.valid))
    if implicit:
        return bc, dict(metrics, loss=bc)
    inputs = jnp.concatenate((own.observation, own.budget[..., None], own.action, z), axis=-1)
    prediction = MLP(2).apply(params["predictor"], inputs)
    expected_reward, cost_logit = prediction[..., 0], prediction[..., 1]
    target_reward = (own.reward - reward_mean) / reward_std
    reward = weighted_mean(jnp.square(expected_reward - target_reward), own.valid)
    cost = weighted_mean(optax.sigmoid_binary_cross_entropy(cost_logit, own.cost / cost_divisor), own.valid)
    positive = own.valid & (own.cost > 0)
    total = bc + reward_weight * reward + cost_weight * cost
    return total, dict(metrics, loss=total,
                       reward_mse=reward, cost_bce=cost, cost_positive_steps=positive.sum(),
                       cost_probability_on_positive=weighted_mean(jax.nn.sigmoid(cost_logit), positive))


def make_update(optimizer, reward_weight, cost_weight, cost_divisor=1):
    def objective(params, spectral, norm, trial, mean, std):
        return loss(params, spectral, norm, trial, mean, std, reward_weight, cost_weight, cost_divisor)

    @jax.jit
    def update(model, state, trial, mean, std):
        params = model["params"]
        spectral = history_model.advance_spectral(params["encoder"], model["spectral"])
        (_, metrics), gradient = jax.value_and_grad(objective, has_aux=True)(
            params, spectral, model["norm"], trial, mean, std,
        )
        changes, state = optimizer.update(gradient, state, params)
        model = dict(model, params=optax.apply_updates(params, changes), spectral=spectral)
        return model, state, metrics

    return update
