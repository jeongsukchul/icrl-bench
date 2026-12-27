"""Fit the DarkPoint DSRL controller with Adjoint Sampling and endpoint replay."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import crax_multitask_posterior as posterior
import jax
import jax.numpy as jnp
import numpy as np
import optax
import run_crax_fm_adjoint_grid as am
import run_crax_fm_policy as fm
import run_crax_fm_scared_tilt as scared
import run_crax_multitask_posterior as study
from crax_native_point import configure_paper_model
from flax.serialization import from_bytes, msgpack_restore, to_bytes

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.flow.fm_adjoint import brownian_bridge

INNER_UPDATES = 8
REPLAY_BATCHES = 8
REPLAY_CAPACITY = am.BATCH * REPLAY_BATCHES
DUAL_RATE = am.DUAL_RATE * INNER_UPDATES
KL_EMA = am.KL_EMA**INNER_UPDATES


class EndpointReplay(NamedTuple):
    prefix: jax.Array
    endpoint: jax.Array
    score_gradient: jax.Array


class State(NamedTuple):
    params: object
    optimizer: object
    log_lambda: jax.Array
    kl_ema: jax.Array
    outer: jax.Array
    replay: EndpointReplay


def build_update(samplers, model, training):
    """Adjoint Sampling Algorithm 1 with conditional endpoint replay."""
    histories, observations = training
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(am.LEARNING_RATE))
    times = (jnp.arange(am.NFE) / am.NFE).reshape((am.NFE, 1, 1))

    def refresh(index, state, budget, fixed_strength):
        key = jax.random.fold_in(jax.random.key(am.FIT_SEED), index * INNER_UPDATES)
        prefix_key, path_key, update_key = jax.random.split(key, 3)
        prefixes = jax.random.randint(prefix_key, (am.BATCH,), 0, len(histories))
        condition, public = histories[prefixes], observations[prefixes]
        endpoint, _, path_kl = samplers.controlled_path(model, state.params, condition, public, path_key)
        endpoint = jax.lax.stop_gradient(endpoint)

        def score(noise):
            code, clip = samplers.endpoint_code(model, noise, condition)
            cost = samplers.cost_value(public, code)
            return cost.sum() / samplers.temperature, (cost.mean(), clip.mean())

        (_, (cost, clip)), gradient = jax.value_and_grad(score, has_aux=True)(endpoint)
        gradient = jax.lax.stop_gradient(gradient)
        slots = (index * am.BATCH + jnp.arange(am.BATCH)) % REPLAY_CAPACITY
        replay = EndpointReplay(state.replay.prefix.at[slots].set(prefixes),
                                state.replay.endpoint.at[slots].set(endpoint),
                                state.replay.score_gradient.at[slots].set(gradient))

        # The dual sees fresh rollout KL. Replay retains unscaled gradients so
        # every inner step uses the current dual's terminal objective.
        kl = path_kl.mean()
        ema = KL_EMA * state.kl_ema + (1 - KL_EMA) * kl
        target_kl = jnp.where(budget > 0, budget, 1.0)
        error = ema / target_kl - 1
        proposal = state.log_lambda + DUAL_RATE * jnp.clip(error, -1, 1)
        proposal = jnp.clip(proposal, -np.log(am.BETA_MAX), -np.log(am.BETA_MIN))
        log_lambda = jnp.where(budget > 0, proposal, state.log_lambda)
        strength = jnp.where(budget > 0, jnp.exp(-log_lambda), fixed_strength)
        valid = jnp.minimum((index + 1) * am.BATCH, REPLAY_CAPACITY)

        def regress(inner_index, carried):
            params, opt_state, _ = carried
            draw_key, bridge_key = jax.random.split(jax.random.fold_in(update_key, inner_index))
            ids = jax.random.randint(draw_key, (am.BATCH,), 0, valid)
            h, o = histories[replay.prefix[ids]], observations[replay.prefix[ids]]
            # The Brownian bridge is exact at the deployed Euler time grid.
            x = brownian_bridge(replay.endpoint[ids][None], times, bridge_key)
            t = jnp.broadcast_to(times, (*x.shape[:-1], 1))
            h = jnp.broadcast_to(h, (am.NFE, *h.shape))
            o = jnp.broadcast_to(o, (am.NFE, *o.shape))
            target = strength * replay.score_gradient[ids]

            def loss(p):
                predicted = samplers.control.apply(p, x, t, h, o)
                return jnp.square(predicted - target[None]).mean()

            value, grads = jax.value_and_grad(loss)(params)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return optax.apply_updates(params, updates), opt_state, value

        params, opt_state, loss = jax.lax.fori_loop(
            0, INNER_UPDATES, regress, (state.params, state.optimizer, jnp.float32(0))
        )
        following = State(params, opt_state, log_lambda, ema, index + 1, replay)
        return following, jnp.stack((loss, kl, strength, cost, clip, jnp.linalg.norm(gradient, axis=-1).mean()))

    @jax.jit
    def advance(state, until, budget, strength):
        return jax.lax.fori_loop(state.outer, until, lambda i, carry: refresh(i, carry[0], budget, strength),
                                (state, jnp.zeros(6)))

    return optimizer, advance


def fit(args, name, initial, advance, validate, budget, strength, source):
    folder = args.output / name
    model_path = folder / "control.msgpack"
    receipt_path = folder / "fit.json"
    spec = dict(
        outer_updates=args.updates // INNER_UPDATES, updates=args.updates, inner_updates=INNER_UPDATES,
        batch_size=am.BATCH, replay_capacity=REPLAY_CAPACITY, fixed_strength=strength,
        path_kl_budget=budget, source_sha256=source["checkpoint_sha256"],
        teacher_sha256=source["teacher_sha256"], fit_seed=am.FIT_SEED,
    )
    study.config(folder, spec)
    if receipt_path.exists():
        receipt = study.read(receipt_path)
        if receipt["checkpoint_sha256"] != sha(model_path):
            raise RuntimeError(f"Changed DSRL Adjoint Sampling checkpoint in {folder}")
        return restored(model_path)
    progress_path = folder / "progress.msgpack"
    state = jax.device_put(from_bytes(initial, progress_path.read_bytes())) if progress_path.exists() else initial
    started = perf_counter()
    while int(state.outer) < spec["outer_updates"]:
        until = min(int(state.outer) + 25, spec["outer_updates"])
        state, metrics = advance(state, jnp.int32(until), jnp.float32(budget), jnp.float32(strength))
        values = np.asarray(metrics)
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite DSRL Adjoint Sampling at outer update {until}: {values}")
        durable_bytes(progress_path, to_bytes(state))
        fields = ("loss", "train_last_kl", "strength", "teacher_cost", "clip_rate", "score_gradient_norm")
        log(folder, dict(stage="fit", outer_updates=until, updates=until * INNER_UPDATES,
                         terminal_gradient_evaluations=until * am.BATCH,
                         lambda_value=float(jnp.exp(state.log_lambda)) if budget else None,
                         train_kl_ema=float(state.kl_ema), seconds=perf_counter() - started,
                         **dict(zip(fields, map(float, values), strict=True))))

    heldout = validate(state.params)
    lambda_value = float(jnp.exp(state.log_lambda)) if budget else None
    actual_strength = 1.0 / lambda_value if budget else strength
    durable_bytes(model_path, to_bytes(state.params))
    atomic(receipt_path, dict(
        **spec, algorithm="dsrl-adjoint-sampling",
        effective_strength=actual_strength, effective_inverse_temperature=actual_strength / source["temperature"],
        lambda_value=lambda_value, train_last_kl_ema=float(state.kl_ema), heldout=heldout,
        terminal_gradient_evaluations=int(state.outer) * am.BATCH,
        endpoint_presentations=args.updates * am.BATCH,
        regression_points=args.updates * am.BATCH * am.NFE,
        seconds=perf_counter() - started, checkpoint_sha256=sha(model_path),
    ))
    return state.params


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--common", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--worker", required=True, choices=("fixed", "dual"))
    cli.add_argument("--strengths", nargs="+", type=float, default=am.DSRL_STRENGTHS)
    cli.add_argument("--kl-budgets", nargs="+", type=float, default=am.DSRL_KL_BUDGETS)
    cli.add_argument("--updates", default=1800, type=int)
    cli.add_argument("--eval-worlds", default=32, type=int)
    cli.add_argument("--eval-seed", default=2026121001, type=int)
    args = cli.parse_args()
    for name, grid in (("--strengths", args.strengths), ("--kl-budgets", args.kl_budgets)):
        if any(not np.isfinite(value) or value <= 0.0 for value in grid):
            cli.error(f"{name} requires positive finite values")
        if len({f"{value:g}" for value in grid}) != len(grid):
            cli.error(f"{name} has settings with duplicate run names")
    if args.updates <= 0 or args.updates % INNER_UPDATES or args.eval_worlds < 2:
        cli.error("Use positive updates divisible by eight and at least two paired evaluation tasks")
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        raise RuntimeError("Select one GPU for this worker")
    jax.config.update("jax_default_matmul_precision", "highest")
    configure_paper_model()
    protocol = posterior.Protocol("darkpoint", 20, 75)
    source = study.read(args.common / "source.json")
    snapshot_path = args.common / "scared_fm.msgpack"
    reference_path = args.common / "policy.msgpack"
    if sha(snapshot_path) != source["checkpoint_sha256"] or sha(reference_path) != source["teacher_sha256"]:
        raise RuntimeError("Changed frozen SCARED, FM or Teacher snapshot")
    settings = teacher.TaskSettings(**study.read(args.common / "fit.json")["settings"])
    snapshot = msgpack_restore(snapshot_path.read_bytes())
    actor = jax.device_put(scared.rollout_policy(snapshot["0"]))
    model = jax.device_put(snapshot["1"])
    samplers = am.Samplers(settings, restored(reference_path), source["temperature"], dsrl=True)
    worker = args.output / "workers" / args.worker
    study.config(worker, dict(
        algorithm="dsrl-adjoint-sampling", fit_seed=am.FIT_SEED, updates=args.updates,
        outer_updates=args.updates // INNER_UPDATES, inner_updates=INNER_UPDATES, replay_capacity=REPLAY_CAPACITY,
        batch_size=am.BATCH, learning_rate=am.LEARNING_RATE, dual_rate=DUAL_RATE, kl_ema=KL_EMA,
        nfe=am.NFE, hold=am.HOLD, eval_seed=args.eval_seed, eval_worlds=args.eval_worlds,
        strengths=list(args.strengths), kl_budgets=list(args.kl_budgets),
        source_sha256=source["checkpoint_sha256"], teacher_sha256=source["teacher_sha256"],
        histories_sha256=sha(args.common / "prefix_histories.npz"),
    ))
    started = perf_counter()
    training, (h, o, worlds) = am.prefixes(args.common, model, protocol)
    log(worker, dict(stage="prefixes_ready", training_prefixes=len(training[0]), heldout_prefixes=len(h),
                     heldout_trajectories=len(np.unique(worlds)), seconds=perf_counter() - started))
    params = samplers.control.init(jax.random.key(am.FIT_SEED), jnp.zeros(settings.code_size), jnp.zeros(1), h[0], o[0])
    optimizer, advance = build_update(samplers, model, training)
    endpoints = jnp.zeros((REPLAY_CAPACITY, settings.code_size))
    replay = EndpointReplay(jnp.zeros(REPLAY_CAPACITY, jnp.int32), endpoints, endpoints)
    initial = State(params, optimizer.init(params), jnp.float32(0), jnp.float32(0), jnp.int32(0), replay)
    validate_batch = am.validation_function(samplers, model)

    def validate(weights):
        return am.validate_diagnostics(np.asarray(validate_batch(weights, h, o)), worlds)

    collector = fm.make_collector(
        protocol, settings, None, particles=am.PARTICLES, nfe=am.NFE, hold=am.HOLD, temperature=None,
        student_actor=scared.actor, latent_sampler=samplers.draw_controlled, diagnostic_size=len(am.DIAGNOSTICS),
    )
    compiled = {}
    conditions = ((f"dsrl-as-fixed-{s:g}", 0.0, s) for s in args.strengths) if args.worker == "fixed" else (
        (f"dsrl-as-kl-{b:g}", b, 0.0) for b in args.kl_budgets
    )
    for name, budget, strength in conditions:
        weights = fit(args, name, initial, advance, validate, budget, strength, source)
        am.evaluate(args, name, protocol, collector, compiled, {**model, "control": weights}, actor, source,
                    categorical=False)
    atomic(worker / "complete.json", dict(completed=True, updates_per_fit=args.updates))


if __name__ == "__main__":
    main()
