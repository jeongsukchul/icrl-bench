"""Predictive BC extracted from the 20261201 Point embedding ablation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from icrl_bench.context.point_embedding import (
    GOAL_MEMORY_SIZE,
    HORIZONS,
    future_targets,
    recorded_goal_memory,
)
from icrl_bench.imitation import explicit_icrl as student
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.dark_learning import MLP, weighted_mean

LATENT_SIZE = 32
OBSERVATIONS, ACTIONS = 23, 2
BATCH_SIZE = 4
FUTURE_WEIGHT = 0.25


class Batch(NamedTuple):
    own: student.Step
    teacher: student.Step
    prefix: np.ndarray
    memory: np.ndarray
    future_goal: np.ndarray
    future_cost: np.ndarray


class Scales(NamedTuple):
    reward_mean: np.ndarray
    reward_std: np.ndarray
    cost_mean: np.ndarray
    cost_std: np.ndarray
    positive_weight: np.ndarray
    weight_mass: np.ndarray


def key(seed, stream):
    return jax.random.fold_in(jax.random.PRNGKey(seed), stream)


def prepare(trial):
    own, teacher = trial.student, trial.teacher
    if (own.valid & teacher.valid).any():
        raise ValueError("The teacher suffix overlaps the student prefix")
    suffix = np.concatenate(
        (
            teacher.observation[:, :-1],
            teacher.budget[:, :-1, None],
            teacher.action[:, :-1],
            teacher.reward[:, :-1, None],
            teacher.cost[:, :-1, None],
            teacher.observation[:, 1:],
            teacher.ended[:, :-1, None],
        ),
        axis=-1,
    )
    transitions = np.where(teacher.valid[:, :-1, None], suffix, trial.token[:, :-1])
    prefix = np.pad(transitions, ((0, 0), (1, 0), (0, 0)))
    goal, cost = future_targets(own)
    return Batch(own, teacher, prefix, recorded_goal_memory(trial), goal, cost)


def describe(batch):
    valid = batch.own.valid
    if not valid.any():
        size = batch.prefix.shape[-1]
        norm = dict(mu=np.zeros(size, np.float32), nu=np.ones(size, np.float32))
        zero, one = np.zeros(2, np.float32), np.ones(2, np.float32)
        return norm, Scales(np.float32(0), np.float32(1), zero, one, one, one)
    # Prefix at t+1 is the observed Student transition at t, including the last Student step.
    shifted = np.pad(batch.prefix[:, 1:], ((0, 0), (0, 1), (0, 0)))
    if valid[:, -1].any():
        raise ValueError("The archived prefixes must leave space for their expert episode")
    tokens = shifted[valid].astype(np.float64)
    norm = dict(
        mu=tokens.mean(axis=0).astype(np.float32), nu=np.square(tokens).mean(axis=0).astype(np.float32)
    )
    rewards = batch.own.reward[valid]
    costs = batch.future_cost[valid]
    freq = batch.future_goal[valid].mean(axis=0)
    positive = np.clip(np.sqrt((1.0 - freq) / np.maximum(freq, 1.0 / len(rewards))), 1.0, 8.0)
    scales = Scales(
        np.float32(rewards.mean()),
        np.float32(max(rewards.std(), 0.01)),
        costs.mean(axis=0),
        np.maximum(costs.std(axis=0), 1.0),
        positive.astype(np.float32),
        (1.0 + freq * (positive - 1.0)).astype(np.float32),
    )
    return norm, scales


def initialize(seed, use_memory, use_prediction):
    model = student.initial_model(key(seed, 100), OBSERVATIONS, ACTIONS, LATENT_SIZE)
    params = model["params"]
    if use_memory:
        dense = params["latent"]["params"]
        params["latent"] = {
            "params": {
                "kernel": dense["kernel"][:, GOAL_MEMORY_SIZE:],
                "bias": dense["bias"][GOAL_MEMORY_SIZE:],
            }
        }
    if use_prediction:
        width = OBSERVATIONS + 1 + ACTIONS + LATENT_SIZE - GOAL_MEMORY_SIZE * use_memory
        params["future_predictor"] = MLP(2 * len(HORIZONS)).init(key(seed, 101), jnp.zeros(width))
    return model


def forward(model, batch, use_memory, use_prediction):
    params = model["params"]
    hidden = net.sequence(params["encoder"], model["spectral"], model["norm"], batch.prefix)
    learned = student.project(params, hidden)
    z = jnp.concatenate((batch.memory, learned), axis=-1) if use_memory else learned
    own, guide = batch.own, batch.teacher
    distribution = student.actor(params, guide.observation, guide.budget, z, ACTIONS)
    bc = -net.log_prob(distribution, guide.action)
    action_mae = jnp.abs(jnp.tanh(distribution[0]) - guide.action).mean(axis=-1)
    observable = jnp.concatenate((own.observation, own.budget[..., None], own.action), axis=-1)
    immediate = MLP(2).apply(params["predictor"], jnp.concatenate((observable, z), axis=-1))
    future = None
    if use_prediction:
        # The extra losses supervise the learned coordinates, including in the memory arm.
        future = MLP(2 * len(HORIZONS)).apply(
            params["future_predictor"], jnp.concatenate((observable, learned), axis=-1)
        )
    return bc, action_mae, immediate, future, learned


def objective(model, batch, scales, use_memory, use_prediction):
    bc, mae, pred, future, _ = forward(model, batch, use_memory, use_prediction)
    valid, labels = batch.own.valid, batch.teacher.valid
    reward = weighted_mean(
        (pred[..., 0] - (batch.own.reward - scales.reward_mean) / scales.reward_std) ** 2, valid
    )
    cost = weighted_mean(optax.sigmoid_binary_cross_entropy(pred[..., 1], batch.own.cost / 5.0), valid)
    imitation = weighted_mean(bc, labels)
    total = imitation + 0.25 * (reward + cost)
    metrics = dict(
        bc_nll=imitation, expert_action_mae=weighted_mean(mae, labels), reward_mse=reward, cost_bce=cost
    )
    if use_prediction:
        reaches, cumulative = jnp.split(future, 2, axis=-1)
        weight = jnp.where(batch.future_goal > 0, scales.positive_weight, 1.0) / scales.weight_mass
        goal_error = (optax.sigmoid_binary_cross_entropy(reaches, batch.future_goal) * weight).mean(axis=-1)
        cost_error = ((cumulative - (batch.future_cost - scales.cost_mean) / scales.cost_std) ** 2).mean(
            axis=-1
        )
        future_goal, future_cost = weighted_mean(goal_error, valid), weighted_mean(cost_error, valid)
        total += FUTURE_WEIGHT * (future_goal + future_cost)
        metrics.update(future_goal_bce=future_goal, future_cost_mse=future_cost)
    return total, dict(metrics, loss=total)


def make_update(optimizer, use_memory, use_prediction):
    @jax.jit
    def update(model, state, batch, scales):
        spectral = net.advance_spectral(model["params"]["encoder"], model["spectral"])

        def loss(params):
            return objective(
                dict(model, params=params, spectral=spectral), batch, scales, use_memory, use_prediction
            )

        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(model["params"])
        updates, state = optimizer.update(grads, state, model["params"])
        return (
            dict(model, params=optax.apply_updates(model["params"], updates), spectral=spectral),
            state,
            metrics,
        )

    return update
