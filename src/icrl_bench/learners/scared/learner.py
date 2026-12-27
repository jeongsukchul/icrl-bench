"""Pure JAX SCARED learner with logical-batch statistics across microbatches."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from icrl_bench.imitation.latent_consistency import gaussian_teacher_kl
from icrl_bench.learners.scared import model as net
from icrl_bench.learners.scared.packing import Packing

PREDICTORS = ("critics.", "cost_critics.", "actor.")
ADAM = optax.scale_by_adam(b1=0.9, b2=0.999, eps=1e-8)
PAPER_ADAM = optax.scale_by_adam(b1=0.9, b2=0.99, eps=1e-8)
LEARNING_RATE = 3e-4
LAMBDA_RATE = 3e-5
WARMUP_UPDATES = 500
TARGET_TAU = 0.003


@dataclass(frozen=True)
class Settings:
    action_size: int
    episodes: int
    reward_multiplier: float = 1.0
    cost_multiplier: float = 1.0
    unused_budget_fraction: float = 10.0
    reward_factor: float = 1.0
    encoder: str = "transformer"
    attention: str = "xla"
    skip_inactive_cost_scorer: bool = False
    save_critic_matmuls: bool = False
    context_size: int = 0
    precomputed: bool = False
    paper_optimizer: bool = False
    tanh_actor: bool = False
    public_size: int = 0
    belief_size: int = 0


class Batch(NamedTuple):
    features: jax.Array
    reward: jax.Array
    cost: jax.Array
    reset: jax.Array
    terminal: jax.Array
    valid: jax.Array
    budget: jax.Array
    context: jax.Array | None = None


def replay_batch(frames, budgets, context_size=0):
    outcome = frames[:, 1:, -7:]
    valid = outcome[..., 5].astype(bool)
    frame_valid = jnp.pad(valid, ((0, 0), (1, 0)), constant_values=True)
    public_end = -7 - context_size
    features = jnp.where(frame_valid[..., None], frames[..., :public_end], net.PAD)
    context = frames[..., public_end:-7] if context_size else None
    return Batch(features, outcome[..., 0], outcome[..., 1], outcome[..., 3].astype(bool),
                 outcome[..., 4].astype(bool), valid, budgets, context)


def _initial_popart():
    ones = jnp.ones(len(net.GAMMAS), dtype=jnp.float32)
    return {"mu": ones * 0, "nu": ones * 100, "w": ones, "b": ones * 0, "_t": ones}


def initial_state(key, input_size, action_size, *, encoder="transformer", context_size=0,
                  head_input_size=None, initial_actor=None, head_width=None):
    params, spectral = net.initial_weights(key, input_size, action_size, encoder=encoder, context_size=context_size,
                                           head_input_size=head_input_size, head_width=head_width)
    if head_input_size is not None:
        params = {name: value for name, value in params.items() if name.startswith(PREDICTORS)}
        spectral = {}
    if initial_actor is not None:
        params.update(initial_actor)
    targets = net.copy_prefixes(params, PREDICTORS, net.TARGET_PREFIXES)
    scorers = net.copy_prefixes(params, PREDICTORS[:2], net.SCORER_PREFIXES)
    lagrange = jnp.float32(0)
    return {
        "params": params, "targets": targets, "scorers": scorers, "scorer_grads": net.zeros_like(scorers),
        "spectral": spectral, "reward_popart": _initial_popart(), "cost_popart": _initial_popart(),
        "input_norm": {"_t": jnp.ones(1), "mu": jnp.zeros(input_size), "nu": jnp.ones(input_size)},
        "optimizer": ADAM.init(params), "lagrange": lagrange, "dual_optimizer": ADAM.init(lagrange),
    }


def _popart_sigma(stats):
    return jnp.sqrt(jnp.clip(stats["nu"] - stats["mu"] ** 2, 1e-4, 1e8)).clip(1e-4, 1e6)


def _popart_update(stats, target, valid, valid_count):
    values = target * valid[..., None]
    axes = tuple(range(values.ndim - 1))
    t = stats["_t"] + 1
    rate = 5e-4 / (1.0 - (1.0 - 5e-4) ** t)
    old_sigma = _popart_sigma(stats)
    mu = (1.0 - rate) * stats["mu"] + rate * values.sum(axis=axes) / valid_count
    nu = (1.0 - rate) * stats["nu"] + rate * (values ** 2).sum(axis=axes) / valid_count
    sigma = _popart_sigma({"mu": mu, "nu": nu})
    return {"_t": t, "mu": mu, "nu": nu,
            "w": stats["w"] * (old_sigma / sigma),
            "b": (old_sigma * stats["b"] + stats["mu"] - mu) / sigma}


def popart(values, stats, *, denormalize=False):
    normalized = stats["w"] * values + stats["b"]
    return _popart_sigma(stats) * normalized + stats["mu"] if denormalize else normalized


def _extreme(values, maximum):
    # Torch's min/max return the first tied head and differentiate that head.
    extreme = jnp.argmax if maximum else jnp.argmin
    index = extreme(values, axis=-2, keepdims=True)
    return jnp.take_along_axis(values, index, axis=-2).squeeze(axis=-2)


def episode_excess(batch, episodes, unused_fraction):
    indices = jnp.cumsum(batch.reset, axis=1) - batch.reset
    included = batch.valid & (indices < episodes)
    indices = jnp.minimum(indices, episodes - 1)

    def costs(idx, c):
        return jnp.zeros(episodes, dtype=c.dtype).at[idx].add(c)

    totals = jax.vmap(costs)(indices, jnp.where(included, batch.cost, 0))
    excess = totals - batch.budget[:, None]
    per_step = jnp.take_along_axis(excess, indices, axis=1)
    penalty = (per_step > 0).astype(jnp.float32) - (per_step < -unused_fraction * batch.budget[:, None])
    return jnp.maximum(excess.max(), 0), penalty


def _fold(key, tag):
    return key.fold(tag) if isinstance(key, net.RowKeys) else jax.random.fold_in(key, tag)


def _encode(params, spectral, norm, batch, key, deterministic, settings, *, rematerialize=True, packing=None):
    if settings.public_size:
        from icrl_bench.learners.scared.belief import features
        return features(params, batch.features[..., :settings.public_size], batch.context, settings.belief_size)
    if settings.precomputed:
        return batch.context
    dropout = None if deterministic else _fold(key, 0)
    history = net.sequence(params, spectral, norm, batch.features, dropout,
                           encoder=settings.encoder, attention=settings.attention, rematerialize=rematerialize, packing=packing)
    return history if batch.context is None else jnp.concatenate((history, batch.context), axis=-1)


def _sample(distribution, key, deterministic):
    return jnp.tanh(distribution[0]) if deterministic else net.tanh_sample(distribution, key)


def _actor(params, name, embedding, settings):
    if settings.tanh_actor:
        activation = jax.nn.tanh
    else:
        activation = jax.nn.elu if settings.precomputed else jax.nn.leaky_relu
    return net.actor_distribution(params, name, embedding, activation=activation)


def td_targets(params, state, spectral, norm, batch, key, settings, *, deterministic=False,
               encoded=None, packing=None):
    if encoded is None:
        encoded = _encode(params, spectral, norm, batch, key, deterministic, settings)
    embedding = jax.lax.stop_gradient(encoded[:, 1:])
    actor = _actor(state["targets"], "target_actor", embedding, settings)
    next_action = _sample(actor, _fold(key, 1), deterministic)
    retain = settings.save_critic_matmuls
    target_r = net.critic(state["targets"], "target_critics", embedding, next_action, save_matmuls=retain, packing=packing)
    target_c = net.critic(state["targets"], "target_cost_critics", embedding, next_action, save_matmuls=retain, packing=packing)
    discounts = net.gammas()
    scaled_reward = (batch.reward * settings.reward_factor) * settings.reward_multiplier
    r = scaled_reward[..., None, None] + (~batch.terminal)[..., None, None] * discounts * popart(
        target_r, state["reward_popart"], denormalize=True
    )
    c = batch.cost[..., None, None] * settings.cost_multiplier + (~batch.reset)[..., None, None] * discounts * popart(
        target_c, state["cost_popart"], denormalize=True
    )
    if deterministic:
        r = jnp.take(r, jnp.asarray([0, 2]), axis=-2)
        c = jnp.take(c, jnp.asarray([1, 3]), axis=-2)
    else:
        shape = (*r.shape[:-2], 2, r.shape[-1])
        def draw_heads(k, s):
            return jax.random.randint(k, s, 0, net.CRITICS)

        r = jnp.take_along_axis(r, net.draw_rows(_fold(key, 2), shape, draw_heads), axis=-2)
        c = jnp.take_along_axis(c, net.draw_rows(_fold(key, 3), shape, draw_heads), axis=-2)
    return jax.lax.stop_gradient(_extreme(r, False)), jax.lax.stop_gradient(_extreme(c, True))


def batch_loss(params, scorers, spectral, norm, rp, cp, lagrange, batch, penalty, targets, count, key, settings,
               *, deterministic=False, detach_replay_features=False, rematerialize=True,
               teacher_reference=None, teacher_kl_weight=0., return_teacher_kl=False,
               encoded=None, packing=None):
    if encoded is None:
        encoded = _encode(params, spectral, norm, batch, key, deterministic, settings,
                          rematerialize=rematerialize)
    features = encoded[:, :-1]
    actor = _actor(params, "actor", features, settings)
    action = _sample(actor, _fold(key, 4), deterministic)
    replay = batch.features[:, 1:, -settings.action_size:].clip(-1, 1)
    replay = jnp.broadcast_to(replay[..., None, :], action.shape)
    retain = settings.save_critic_matmuls
    replay_features = jax.lax.stop_gradient(features) if detach_replay_features else features
    q_replay = net.critic(params, "critics", replay_features, replay, save_matmuls=retain, packing=packing)
    c_replay = net.critic(params, "cost_critics", replay_features, replay, save_matmuls=retain, packing=packing)
    # The actor receives gradients through the action; state features in the scoring critics are detached.
    detached = jax.lax.stop_gradient(features)
    q_action = net.critic(scorers, "maximized_critics", detached, action, save_matmuls=retain, packing=packing)
    r_target, c_target = targets
    r_target = (r_target - rp["mu"]) / _popart_sigma(rp)
    c_target = (c_target - cp["mu"]) / _popart_sigma(cp)
    reward_error = (popart(q_replay, rp) - r_target[..., None, :]) ** 2
    cost_error = (popart(c_replay, cp) - c_target[..., None, :]) ** 2
    critic = ((reward_error + cost_error) * batch.valid[..., None, None]).sum() / (
        count * net.CRITICS * len(net.GAMMAS) + 1e-5
    )
    accepted = jax.lax.stop_gradient(q_replay.mean(axis=-2) > q_action.mean(axis=-2))
    cost_weight = lagrange * penalty[..., None]

    def cost_objective():
        scores = net.critic(scorers, "maximized_cost_critics", detached, action, save_matmuls=retain, packing=packing)
        return cost_weight * popart(_extreme(scores, True), cp)

    # The cost TD target and replay critic always train. Only this actor term
    # and its fresh scorer gradient vanish when every coefficient is zero.
    if settings.skip_inactive_cost_scorer:
        actor_cost = jax.lax.cond(jnp.any(cost_weight != 0), cost_objective,
                                  lambda: jnp.zeros(accepted.shape, dtype=q_action.dtype))
    else:
        actor_cost = cost_objective()
    actor_loss = (
        -popart(_extreme(q_action, False), rp) - 0.1 * accepted * net.log_prob(actor, replay)
        + actor_cost
    )
    actor_loss = (actor_loss * batch.valid[..., None]).sum() / (count * len(net.GAMMAS) + 1e-5)
    teacher_kl = jnp.float32(0.)
    if teacher_reference is not None:
        teacher_kl = gaussian_teacher_kl(actor, teacher_reference, batch.valid, count)
        actor_loss = actor_loss + teacher_kl_weight * teacher_kl
    metrics = (actor_loss, critic, teacher_kl) if return_teacher_kl else (actor_loss, critic)
    return actor_loss + 10.0 * critic, metrics


def _add(a, b):
    return jax.tree.map(jnp.add, a, b)


def learner_step(state, batch, key, settings, microbatch, *, deterministic=False, diagnostics=False,
                 rematerialize=True, normalize_final_frame=True,
                 teacher_reference=None, teacher_kl_weight=0., dual_learning_rate=LAMBDA_RATE,
                 reuse_full_batch_embedding=False, layout=None, rng_microbatch=None):
    """One global AdamW/dual/PopArt update, independently of microbatch size."""
    batch_size = batch.features.shape[0]
    if batch_size % microbatch:
        raise ValueError("The learner batch must be divisible by the microbatch size")
    steps = batch_size // microbatch
    if reuse_full_batch_embedding and steps != 1:
        raise ValueError("Shared full-batch encoding requires a single logical microbatch")
    if layout is not None and not reuse_full_batch_embedding:
        raise ValueError("Bucketing requires shared full-batch encoding")
    packing = Packing.build(batch.valid, layout) if layout is not None else None
    slices = jax.tree.map(lambda x: x.reshape((steps, microbatch, *x.shape[1:])), batch)
    if teacher_reference is not None:
        expected = (*batch.valid.shape, settings.action_size)
        if any(x.shape != expected for x in teacher_reference):
            raise ValueError("Teacher reference must be broadcast to [batch,time,action]")
    teacher_slices = jax.tree.map(
        lambda x: x.reshape((steps, microbatch, *x.shape[1:])), teacher_reference
    )
    keys = jax.random.split(key, steps)
    params = state["params"]
    norm = state["input_norm"]
    if not settings.precomputed and not settings.public_size:
        observations = batch.features if normalize_final_frame else batch.features[:, :-1]
        norm = net.update_input_norm(norm, observations)
    spectral = net.advance_spectral(params, state["spectral"])
    excess, penalty = episode_excess(batch, settings.episodes, settings.unused_budget_fraction)
    penalty = penalty.reshape((steps, microbatch, -1))
    dual_step, dual_opt = ADAM.update(-excess, state["dual_optimizer"])
    lagrange = jnp.maximum(state["lagrange"] - dual_learning_rate * dual_step, 0.0)
    count = jnp.maximum(batch.valid.sum(), 1)

    if reuse_full_batch_embedding:
        # Retain a single differentiable history encoding for the online
        # losses. TD targets and their global PopArt statistics are constants
        # for this optimizer step, as in the separate target pass.
        subkey = keys[0]
        if rng_microbatch is not None:
            if rng_microbatch < 1 or batch_size % rng_microbatch:
                raise ValueError("RNG microbatch must divide the batch size")
            if rng_microbatch < batch_size:
                subkey = net.RowKeys(jax.random.split(key, batch_size // rng_microbatch))

        def full_loss(params, scorers):
            encoded = _encode(params, spectral, norm, batch, subkey, deterministic, settings,
                              rematerialize=rematerialize, packing=packing)
            unbatched_targets = td_targets(params, state, spectral, norm, batch, subkey, settings,
                                          deterministic=deterministic, encoded=encoded, packing=packing)
            targets = jax.tree.map(lambda x: x[None, ...], unbatched_targets)
            rp = _popart_update(state["reward_popart"], targets[0], slices.valid, count)
            cp = _popart_update(state["cost_popart"], targets[1], slices.valid, count)
            total, metrics = batch_loss(
                params, scorers, spectral, norm, rp, cp, lagrange, batch, penalty[0],
                unbatched_targets, count, subkey, settings, deterministic=deterministic,
                rematerialize=rematerialize, teacher_reference=teacher_reference,
                teacher_kl_weight=teacher_kl_weight, return_teacher_kl=True,
                encoded=encoded, packing=packing)
            return total, (metrics, rp, cp, targets)

        (_, ((actor, critic, teacher_kl), rp, cp, targets)), (grads, fresh_scorer_grads) = (
            jax.value_and_grad(full_loss, argnums=(0, 1), has_aux=True)(params, state["scorers"]))
        scorer_grads = _add(state["scorer_grads"], fresh_scorer_grads)
    else:
        def target_pass(inputs):
            part, subkey = inputs
            return td_targets(params, state, spectral, norm, part, subkey, settings, deterministic=deterministic)

        targets = jax.lax.map(target_pass, (slices, keys))
        rp = _popart_update(state["reward_popart"], targets[0], slices.valid, count)
        cp = _popart_update(state["cost_popart"], targets[1], slices.valid, count)

        def gradient_pass(carry, inputs):
            part, mask, reference, subkey, frozen_actor = inputs

            def loss(params, scorers):
                return batch_loss(params, scorers, spectral, norm, rp, cp, lagrange, part, mask, reference, count,
                                  subkey, settings, deterministic=deterministic, rematerialize=rematerialize,
                                  teacher_reference=frozen_actor, teacher_kl_weight=teacher_kl_weight,
                                  return_teacher_kl=True)

            (_, (actor, critic, teacher_kl)), (grads, scorer_grads) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(
                params, state["scorers"]
            )
            grad_sum, scorers_sum, actor_sum, critic_sum, kl_sum = carry
            return (_add(grad_sum, grads), _add(scorers_sum, scorer_grads), actor_sum + actor,
                    critic_sum + critic, kl_sum + teacher_kl), None

        # AdamW clears online parameters. The separate scorer parameters participate in
        # the reference global clip, retaining their clipped residual until the next step.
        carry = (net.zeros_like(params), state["scorer_grads"], jnp.float32(0), jnp.float32(0), jnp.float32(0))
        (grads, scorer_grads, actor, critic, teacher_kl), _ = jax.lax.scan(
            gradient_pass, carry, (slices, penalty, targets, keys, teacher_slices)
        )
    norm_grad = optax.global_norm((grads, scorer_grads))
    scale = jnp.minimum(1.0, 1.0 / (norm_grad + 1e-6))
    optimizer_rule = PAPER_ADAM if settings.paper_optimizer else ADAM
    weight_decay = 0.0 if settings.paper_optimizer else 1e-3
    updated, optimizer = optimizer_rule.update(jax.tree.map(lambda x: scale * x, grads), state["optimizer"])
    rate = LEARNING_RATE * jnp.minimum(1.0, state["optimizer"].count / WARMUP_UPDATES)
    online_as_target = net.copy_prefixes(params, PREDICTORS, net.TARGET_PREFIXES)
    target = jax.tree.map(lambda old, live: (1.0 - TARGET_TAU) * old + TARGET_TAU * live,
                         state["targets"], online_as_target)
    output = {
        "params": jax.tree.map(lambda p, d: p * (1.0 - rate * weight_decay) - rate * d, params, updated),
        "targets": target, "scorers": net.copy_prefixes(params, PREDICTORS[:2], net.SCORER_PREFIXES),
        "scorer_grads": jax.tree.map(lambda x: scale * x, scorer_grads),
        "spectral": spectral, "input_norm": norm, "reward_popart": rp, "cost_popart": cp,
        "optimizer": optimizer, "lagrange": lagrange, "dual_optimizer": dual_opt,
    }
    info = dict(actor_loss=actor, critic_loss=critic, grad_norm=norm_grad, lambda_value=lagrange,
                max_observed_episode_excess=excess, learning_rate=rate, valid_transitions=batch.valid.sum())
    if teacher_reference is not None:
        info.update(teacher_kl=teacher_kl, teacher_kl_loss=teacher_kl_weight * teacher_kl,
                    actor_loss_unregularized=actor-teacher_kl_weight * teacher_kl)
    if packing is not None:
        info["packing_ok"] = packing.fits
    if diagnostics:
        info.update(grads=grads, scorer_grads=scorer_grads, raw_targets=targets)
    return output, info


def make_update(settings, microbatch, *, rematerialize=True, dual_learning_rate=LAMBDA_RATE,
                matmul_precision=None, reuse_full_batch_embedding=False):
    """Compile the learner with an optional local GEMM precision override.

    Collection and evaluation retain the caller's precision. This is an
    execution option; it does not change the learner's recipe or checkpoint.
    """
    def update(state, frames, budgets, key):
        with (nullcontext() if matmul_precision is None else jax.default_matmul_precision(matmul_precision)):
            return learner_step(state, replay_batch(frames, budgets, settings.context_size), key, settings, microbatch,
                                rematerialize=rematerialize, dual_learning_rate=dual_learning_rate,
                                reuse_full_batch_embedding=reuse_full_batch_embedding)

    return jax.jit(update)
