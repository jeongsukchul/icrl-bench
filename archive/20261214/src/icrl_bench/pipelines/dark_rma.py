"""Frozen context adaptation and direct-z flow matching for DarkPoint."""

import jax
import jax.numpy as jnp
import optax

from icrl_bench.adaptation.latent_flow import SIGMA0, flow_matching_prediction
from icrl_bench.envs.crax.dark_env import ACTION, OBS
from icrl_bench.flow.adjoint import AdjointConfig, VectorField, sample_ode
from icrl_bench.pipelines.dark_learning import (
    ADAPTER,
    LATENT,
    MEMORY,
    RECURRENT,
    SIGNALS,
    act,
    explore,
    features,
    nominal_context,
    prefix_states,
    value,
    weighted_mean,
    world_encoding,
)

FLOW = VectorField((128, 128, 128), LATENT)
METHODS = ("oracle", "nominal", "fm1", "fm_risk", "fm_risk_info")


def init_adapter(key, observation_size=OBS, action_size=ACTION):
    recurrent, adapter = jax.random.split(key)
    return {
        "history": RECURRENT.init(recurrent, jnp.zeros(MEMORY), jnp.zeros(2 * observation_size + action_size + 3)),
        "adapter": ADAPTER.init(adapter, jnp.zeros(MEMORY + observation_size)),
    }


def fit_step(optimizer, loss):
    @jax.jit
    def update(weights, state, *batch):
        metric, grad = jax.value_and_grad(loss)(weights, *batch)
        updates, state = optimizer.update(grad, state, weights)
        return optax.apply_updates(weights, updates), state, metric

    return update


def adapter_loss(params, teacher, batch, *, encode_world=world_encoding):
    present = batch.events.observation
    hidden = prefix_states(params["history"], batch.events.token, batch.events.valid)
    target = encode_world(teacher["history"], batch.layout)
    predicted = nominal_context(params["adapter"], hidden, present)
    return weighted_mean(jnp.mean((predicted - target[:, None]) ** 2, axis=-1), batch.events.valid)


def nominal_behavior(params, memory, obs, budget, layout, keys, noise):
    z = nominal_context(params["adapter"], memory, obs)
    return explore(act(params["teacher"]["actor"], features(obs, budget, z)), keys, noise)


@jax.jit
def rows(params, batch):
    event = batch.events
    condition, target = context_rows(params, batch)
    model = jnp.concatenate((features(event.observation, event.budget, target), event.action), axis=-1)
    outcome = 2 * (event.reward > 0).astype(jnp.int32) + (event.cost > 0).astype(jnp.int32)
    return condition, target, model, outcome


def context_rows(params, batch, *, encode_world=world_encoding):
    event = batch.events
    memory = prefix_states(params["history"], event.token, event.valid)
    nominal = nominal_context(params["adapter"], memory, event.observation)
    condition = jnp.concatenate((memory, event.observation, nominal), axis=-1)
    z = encode_world(params["teacher"]["history"], batch.layout)
    target = jnp.broadcast_to(z[:, None], (*event.observation.shape[:2], LATENT))
    return condition, target


def init_flow(key, observation_size=OBS, *, history_size=MEMORY):
    return FLOW.init(key, jnp.zeros(history_size + observation_size + LATENT), jnp.zeros(LATENT), jnp.zeros(1))


def init_signals(key):
    return SIGNALS.init(key, jnp.zeros(OBS + 1 + LATENT + ACTION))


def flow_loss(params, condition, target, key):
    return flow_matching_prediction(FLOW, params, condition, target, key)[0]


def signal_loss(params, rows, outcome):
    return optax.softmax_cross_entropy_with_integer_labels(SIGNALS.apply(params, rows), outcome).mean()


def propose_contexts(params, memory, obs, nominal, key, count, solver):
    return sample_contexts(params, jnp.concatenate((memory, obs, nominal)), key, count, solver)


def sample_contexts(params, raw, key, count, solver):
    condition = (raw - params["mean"]) / params["scale"]

    def proposal(noise_key):
        return sample_ode(
            None, lambda h, z, t: FLOW.apply(params["flow"], h, z, t), condition, noise_key, solver
        )[0]

    first = jax.random.fold_in(key, 17)
    if count == 1:
        return proposal(first)[None]
    remaining = jax.random.split(jax.random.fold_in(first, 1), count - 1)
    return jax.vmap(proposal)(jnp.concatenate((first[None], remaining), axis=0))


def choose_context(params, obs, budget, worlds, *, use_info=False, info_weight=0.25,
                   action_fn=act, cost_scale=1.0):
    teacher = params["teacher"]
    states = jax.vmap(lambda z: features(obs, budget, z))(worlds)
    actions = action_fn(teacher["actor"], states)

    def score(action):
        rewards = jax.vmap(lambda e: value(teacher["reward"], e, action))(states)
        costs = jax.vmap(lambda e: value(teacher["cost"], e, action, cost=True))(states)
        if use_info:
            inputs = jnp.concatenate((states, jnp.broadcast_to(action, (len(worlds), ACTION))), axis=-1)
            log_p = jax.nn.log_softmax(SIGNALS.apply(params["signals"], inputs))
            p = jnp.exp(log_p)
            log_marginal = jax.scipy.special.logsumexp(log_p, axis=0) - jnp.log(len(worlds))
            info = jnp.mean(jnp.sum(p * (log_p - log_marginal), axis=-1))
        else:
            info = 0.0
        return rewards.mean() + info_weight * info, costs.mean()

    score, cost = jax.vmap(score)(actions)
    feasible = cost <= cost_scale * jnp.maximum(budget, 0)
    chosen = jnp.where(jnp.any(feasible), jnp.argmax(jnp.where(feasible, score, -jnp.inf)), jnp.argmin(cost))
    return chosen, actions[chosen]


def make_policy(particles, ode_steps, info_weight=0.25):
    solver = AdjointConfig(steps=ode_steps, sigma0=SIGMA0)

    def policy(params, memory, obs, budget, layout, keys, noise):
        teacher = params["teacher"]
        nominal = nominal_context(params["adapter"], memory, obs)

        def motor(z):
            return act(teacher["actor"], features(obs, budget, z))

        def proposals(count):
            return propose_contexts(params, memory, obs, nominal, keys[0], count, solver)

        def select(use_info):
            return choose_context(params, obs, budget, proposals(particles),
                                  use_info=use_info, info_weight=info_weight)[1]

        return jax.lax.switch(params["method"], (
            lambda: motor(world_encoding(teacher["history"], layout)),
            lambda: motor(nominal),
            lambda: motor(proposals(1)[0]),
            lambda: select(False),
            lambda: select(True),
        ))

    return policy
