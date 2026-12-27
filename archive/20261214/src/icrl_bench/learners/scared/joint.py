"""SCARED's replay learner with an explicit, trainable public-history latent.

Only the live encoder/latent and its head input differ from the released
learner. The multi-discount actor, two four-head Q ensembles, TD masks,
PopArt, filtered behavior regression and empirical episode penalty are
reused from scared_learner. The frozen-encoder control uses the same loss.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import learner as scared
from icrl_bench.learners.scared import model as net
from icrl_bench.pipelines.dark_learning import MLP

ACTOR_LAYERS = ("in_layer", "layers.0", "out_layer")


@dataclass(frozen=True)
class Settings:
    episodes: int = 20
    observations: int = 23
    actions: int = 2
    joint: bool = True
    learning_rate: float = 3e-4
    encoder_lr_ratio: float = 1.
    ip_weight: float = .1
    reward_mean: float = 0.
    reward_std: float = .1
    dual_rate: float = scared.LAMBDA_RATE
    initial_lambda: float = 0.
    warmup_updates: int = scared.WARMUP_UPDATES
    critic_warmup_updates: int = 0
    detach_td_encoder: bool = False

    def head_settings(self):
        return scared.Settings(
            self.actions, self.episodes, reward_multiplier=10., cost_multiplier=.1,
            unused_budget_fraction=1., precomputed=True, paper_optimizer=True,
            skip_inactive_cost_scorer=True, save_critic_matmuls=True)


class Batch(NamedTuple):
    # State frames have T+1 entries; transition fields have T.
    prefix: jax.Array
    observation: jax.Array
    budget: jax.Array
    action: jax.Array
    reward: jax.Array
    cost: jax.Array
    reset: jax.Array
    terminal: jax.Array
    valid: jax.Array
    initial_budget: jax.Array
    cached_context: jax.Array | None = None


def import_actor(model):
    """Tile the single-discount BC head without changing its primary policy."""
    source = model["params"]["actor"]["params"]
    out = {}
    for i, layer in enumerate(ACTOR_LAYERS):
        dense = source[f"Dense_{i}"]
        repeat = len(net.GAMMAS) if i == 2 else 1
        out[f"actor.base.{layer}.weight"] = jnp.tile(dense["kernel"].T, (repeat, 1))
        out[f"actor.base.{layer}.bias"] = jnp.tile(dense["bias"], repeat)
    return out


def primary_actor(heads, action_size):
    result = {}
    for i, name in enumerate(ACTOR_LAYERS):
        w, b = (heads[f"actor.base.{name}.{suffix}"] for suffix in ("weight", "bias"))
        if i == 2:
            w, b = w[-2 * action_size:], b[-2 * action_size:]
        result[f"Dense_{i}"] = {"kernel": w.T, "bias": b}
    return {"params": result}


def initial_state(model, key, settings):
    if "posterior" in model:
        raise ValueError("Use a deterministic explicit-latent starting model")
    latent_size = model["params"]["latent"]["params"]["bias"].size
    width = settings.observations + 1 + latent_size
    state = scared.initial_state(key, settings.actions, settings.actions,
                                  head_input_size=width, initial_actor=import_actor(model))
    params = {k: model["params"][k] for k in ("encoder", "latent", "predictor")}
    params["heads"] = state["params"]
    lagrange = jnp.asarray(settings.initial_lambda, jnp.float32)
    return dict(state, params=params, spectral=model["spectral"], input_norm=model["norm"],
                optimizer=scared.PAPER_ADAM.init(params), lagrange=lagrange,
                dual_optimizer=scared.ADAM.init(lagrange))


def deployed(state, action_size=2):
    """Export only public inputs and the primary actor, not training Q heads."""
    params = state["params"]
    return dict(params={k: params[k] for k in ("encoder", "latent", "predictor")} |
                {"actor": primary_actor(params["heads"], action_size)},
                spectral=state["spectral"], norm=state["input_norm"])


def encode(params, spectral, norm, batch):
    if batch.cached_context is not None:
        return batch.cached_context
    hidden = net.sequence(params["encoder"], spectral, norm, batch.prefix)
    z = icrl.project(params, hidden)
    return jnp.concatenate((batch.observation, batch.budget[..., None], z), axis=-1)


def legacy_batch(batch, context):
    # scared.batch_loss reads the executed replay action from the next frame.
    actions = jnp.pad(batch.action, ((0, 0), (1, 0), (0, 0)))
    return scared.Batch(actions, batch.reward, batch.cost, batch.reset, batch.terminal,
                        batch.valid, batch.initial_budget, context)


def predict_feedback(params, context, action, observations):
    # Preserve the exact BC+IP head input order. Actor and Q features are
    # [o,b,z], whereas the pretrained interaction predictor is [o,b,a,z].
    offset = observations + 1
    inputs = jnp.concatenate((context[..., :offset], action, context[..., offset:]), axis=-1)
    return MLP(2).apply(params["predictor"], inputs)


def _add(a, b):
    return jax.tree.map(jnp.add, a, b)


def learner_step(state, batch, key, settings, microbatch, *, diagnostics=False):
    """One logical update; global statistics and clipping over all microbatches.

    Recompute complete histories using the live encoder on both passes. The
    target pass and scorer state arguments are gradient-stopped by the
    inherited SCARED objectives; replay TD and action gradients train z.
    No future token, expert action label, or privileged state enters replay.
    """
    size = batch.valid.shape[0]
    if size % microbatch:
        raise ValueError("Batch size must be divisible by its microbatch size")
    steps = size // microbatch
    slices = jax.tree.map(lambda x: x.reshape((steps, microbatch, *x.shape[1:])), batch)
    keys = jax.random.split(key, steps)
    params = state["params"]
    norm = state["input_norm"]
    critic_only = state["optimizer"].count < settings.critic_warmup_updates
    spectral = (jax.lax.cond(critic_only, lambda: state["spectral"],
                             lambda: net.advance_spectral(params["encoder"], state["spectral"]))
                if settings.joint else state["spectral"])
    head_settings = settings.head_settings()
    excess, penalty = scared.episode_excess(legacy_batch(batch, None), settings.episodes, 1.)
    penalty = penalty.reshape((steps, microbatch, -1))
    dual_step, dual_opt = scared.ADAM.update(-excess, state["dual_optimizer"])
    lagrange = jnp.maximum(state["lagrange"] - settings.dual_rate * dual_step, 0.)
    count = jnp.maximum(batch.valid.sum(), 1)

    def target_pass(inputs):
        part, rng = inputs
        context = encode(params, spectral, norm, part)
        return scared.td_targets(params["heads"], state, {}, norm, legacy_batch(part, context),
                                  rng, head_settings)

    targets = jax.lax.map(target_pass, (slices, keys))
    rp = scared._popart_update(state["reward_popart"], targets[0], slices.valid, count)
    cp = scared._popart_update(state["cost_popart"], targets[1], slices.valid, count)

    def gradient_pass(carry, inputs):
        part, mask, reference, rng = inputs

        def objective(p, scorers):
            context = encode(p, spectral, norm, part)
            if not settings.joint:
                context = jax.lax.stop_gradient(context)
            elif settings.critic_warmup_updates:
                context = jnp.where(critic_only, jax.lax.stop_gradient(context), context)
            objective, (actor, critic) = scared.batch_loss(
                p["heads"], scorers, {}, norm, rp, cp, lagrange,
                legacy_batch(part, context), mask, reference, count, rng, head_settings,
                detach_replay_features=settings.detach_td_encoder)
            # Auxiliary supervision comes only from the Student's executed transitions.
            prediction = predict_feedback(p, context[:, :-1], part.action, settings.observations)
            reward = (part.reward - settings.reward_mean) / settings.reward_std
            r_ip = jnp.where(part.valid, jnp.square(prediction[..., 0] - reward), 0.).sum() / count
            c_ip = jnp.where(part.valid, optax.sigmoid_binary_cross_entropy(
                prediction[..., 1], part.cost / 5.), 0.).sum() / count
            loss = objective + settings.ip_weight * (r_ip + c_ip)
            if settings.critic_warmup_updates:
                loss = jnp.where(critic_only, 10. * critic, loss)
            return loss, jnp.stack((actor, critic, r_ip, c_ip))

        (_, metrics), (grads, sg) = jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)(
            params, state["scorers"])
        g, sg_carry, m = carry
        return (_add(g, grads), _add(sg_carry, sg), m + metrics), None

    carry = (net.zeros_like(params), state["scorer_grads"], jnp.zeros(4, jnp.float32))
    (grads, scorer_grads, metrics), _ = jax.lax.scan(
        gradient_pass, carry, (slices, penalty, targets, keys))
    grad_norm = optax.global_norm((grads, scorer_grads))
    clip = jnp.minimum(1., 1. / (grad_norm + 1e-6))
    updates, optimizer = scared.PAPER_ADAM.update(jax.tree.map(lambda x: clip * x, grads), state["optimizer"])
    rate = settings.learning_rate * jnp.minimum(
        1., state["optimizer"].count / max(settings.warmup_updates, 1))
    # Newly unfrozen policy/representation parameters get their own warmup
    # rather than their first Adam update already using the full critic LR.
    policy_age = jnp.maximum(state["optimizer"].count - settings.critic_warmup_updates, 0)
    policy_rate = settings.learning_rate * jnp.minimum(1., policy_age / max(settings.warmup_updates, 1))
    policy_scale = policy_rate / jnp.maximum(rate, 1e-12)
    updates["heads"] = {k: v * policy_scale if k.startswith("actor.") else v
                        for k, v in updates["heads"].items()}
    updates["predictor"] = jax.tree.map(lambda x: x * policy_scale, updates["predictor"])
    # Keep optimization density and global clipping identical in the joint
    # and frozen controls; no weight decay in the paper's Adam settings.
    for name in ("encoder", "latent"):
        factor = settings.encoder_lr_ratio * policy_scale if settings.joint else 0.
        updates[name] = jax.tree.map(lambda d: factor * d, updates[name])
    live_targets = net.copy_prefixes(params["heads"], scared.PREDICTORS, net.TARGET_PREFIXES)
    targets_ema = jax.tree.map(lambda old, new: (1. - scared.TARGET_TAU) * old + scared.TARGET_TAU * new,
                               state["targets"], live_targets)
    output = dict(
        state, params=jax.tree.map(lambda p, d: p - rate * d, params, updates),
        targets=targets_ema,
        scorers=net.copy_prefixes(params["heads"], scared.PREDICTORS[:2], net.SCORER_PREFIXES),
        scorer_grads=jax.tree.map(lambda x: clip * x, scorer_grads),
        spectral=spectral, reward_popart=rp, cost_popart=cp, optimizer=optimizer,
        lagrange=lagrange, dual_optimizer=dual_opt)
    info = dict(actor_loss=metrics[0], critic_loss=metrics[1],
                ip_reward=metrics[2], ip_cost=metrics[3], grad_norm=grad_norm,
                encoder_grad_norm=optax.global_norm((grads["encoder"], grads["latent"])),
                lambda_value=lagrange, max_observed_episode_excess=excess,
                penalty_fraction=jnp.sum((penalty > 0) & slices.valid) / count,
                learning_rate=rate, policy_learning_rate=policy_rate, sampled_transitions=batch.valid.sum(),
                critic_only=critic_only.astype(jnp.float32),
                reward_target_mean=(targets[0][..., -1] * slices.valid).sum() / count,
                cost_target_mean=(targets[1][..., -1] * slices.valid).sum() / count)
    if diagnostics:
        info.update(raw_targets=targets, gradients=grads)
    return output, info


def make_update(settings, microbatch):
    return jax.jit(lambda state, batch, rng: learner_step(state, batch, rng, settings, microbatch))


def make_validation(settings):
    """Behavior drift and observed-feedback error on fixed held-out histories."""
    @jax.jit
    def evaluate(state, batch, reference_context, reference_mean, reference_logstd):
        context = encode(state["params"], state["spectral"], state["input_norm"], batch)[:, :-1]
        mean, logstd = net.actor_distribution(state["params"]["heads"], "actor", context,
                                               primary=True, activation=jax.nn.elu)
        kl = jnp.sum(logstd - reference_logstd + .5 * (
            jnp.exp(2. * (reference_logstd - logstd)) +
            jnp.square((reference_mean - mean) * jnp.exp(-logstd)) - 1.), axis=-1)
        mae = jnp.abs(jnp.tanh(mean) - jnp.tanh(reference_mean)).mean(-1)
        offset = settings.observations + 1
        drift = jnp.square(context[..., offset:] - reference_context[..., offset:]).mean(-1)
        prediction = predict_feedback(state["params"], context, batch.action, settings.observations)
        reward = (batch.reward - settings.reward_mean) / settings.reward_std
        rerr = jnp.square(prediction[..., 0] - reward)
        cerr = optax.sigmoid_binary_cross_entropy(prediction[..., 1], batch.cost / 5.)
        def mean_valid(x):
            return jnp.where(batch.valid, x, 0.).sum() / jnp.maximum(batch.valid.sum(), 1)
        return dict(kl_from_initial=mean_valid(jnp.maximum(kl, 0.)), mean_action_drift=mean_valid(mae),
                    latent_drift_rms=jnp.sqrt(mean_valid(drift)), ip_reward_mse=mean_valid(rerr),
                    ip_cost_bce=mean_valid(cerr))
    return evaluate


def make_replay_update(settings, batch_size, microbatch, block_updates):
    """Fixed-shape GPU replay sampling and a scan of complete logical updates."""
    @jax.jit
    def update(state, storage, size, rng):
        def step(current, key):
            sample_key, learner_key = jax.random.split(key)
            indices = jax.random.randint(sample_key, (batch_size,), 0, size)
            batch = jax.tree.map(lambda x: x[indices], storage)
            return learner_step(current, batch, learner_key, settings, microbatch)
        return jax.lax.scan(step, state, jax.random.split(rng, block_updates))
    return update
