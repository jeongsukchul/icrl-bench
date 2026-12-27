"""Compare categorical FM tilting, direct Adjoint Matching and DSRL on DarkPoint."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import crax_multitask_posterior as posterior
import jax
import jax.numpy as jnp
import numpy as np
import optax
import run_crax_fm_policy as fm
import run_crax_fm_scared_tilt as scared
import run_crax_multitask_posterior as study
from crax_native_point import configure_paper_model
from flax.serialization import from_bytes, msgpack_restore, to_bytes

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.flow import fm_adjoint as adjoint
from icrl_bench.context.estimators.native_direct_z import Velocity, decode, samples

TEMPERATURE_STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
KL_BUDGETS = (0.05, 0.15, 0.35, 0.7, 1.4)
DSRL_STRENGTHS = (0.25, 1.0, 4.0)
DSRL_KL_BUDGETS = (0.05, 0.35, 1.4)
NFE, HOLD, PARTICLES = 16, 8, 16
BATCH, FIT_SEED = 128, 2026121202
LEARNING_RATE, DUAL_RATE, KL_EMA = 3e-4, 0.008, 0.95
BETA_MIN, BETA_MAX = 0.025, 32.0
DIAGNOSTICS = ("kl_nats", "teacher_cost", "clip_rate")


class FitState(NamedTuple):
    params: object
    optimizer: object
    log_lambda: jax.Array
    kl_ema: jax.Array
    step: jax.Array


def prefixes(common, model, protocol):
    """Encode stored causal replay; no environment interaction or eval task data."""
    with np.load(common / "prefix_histories.npz", allow_pickle=False) as arrays:
        frames, evidence, valid, validation = (
            arrays[name] for name in ("frames", "evidence", "valid", "validation")
        )

    @jax.jit
    def encode(frame, observed):
        h = net.sequence(model["params"]["encoder"], model["spectral"], model["stats"]["norm"],
                         frame, attention=fm.ATTENTION, rematerialize=False)
        return posterior.condition("fm", h, observed)

    rng = np.random.default_rng(FIT_SEED)
    condition, public, split, world = [], [], [], []
    for start in range(0, len(frames), 8):
        batch = frames[start:start + 8]
        hidden = np.asarray(encode(batch, evidence[start:start + 8]))
        for row, frame in enumerate(batch):
            lane = start + row
            step = np.rint(frame[..., protocol.public_size - 1] * protocol.H).astype(int)
            eligible = np.flatnonzero(valid[lane] & (step % HOLD == 0))
            if not len(eligible) or eligible[0] != 0:
                raise RuntimeError("Missing initial refresh in committed Student replay")
            keep = np.sort(rng.choice(eligible[1:], min(63, len(eligible) - 1), replace=False))
            keep = np.r_[0, keep]
            condition.append(hidden[row, keep])
            public.append(frame[keep, :protocol.public_size])
            split.extend([validation[lane]] * len(keep))
            world.extend([lane] * len(keep))
    h, o, split, world = map(np.asarray, (np.concatenate(condition), np.concatenate(public), split, world))
    if not np.isfinite(h).all() or not np.isfinite(o).all():
        raise RuntimeError("Nonfinite FM replay conditions")
    return (jnp.asarray(h[~split]), jnp.asarray(o[~split])), (
        jnp.asarray(h[split]), jnp.asarray(o[split]), world[split]
    )


class Samplers:
    def __init__(self, settings, reference, temperature, *, dsrl=False):
        self.control = adjoint.Control(settings.code_size)
        self.velocity = Velocity(settings.code_size)
        self.dimension = settings.code_size
        self.temperature = temperature
        self.dsrl = dsrl
        self.cost = teacher.value_module(settings)
        self.cost_params = reference["cost_value"]

    def cost_value(self, public, code):
        return self.cost.apply(self.cost_params, jnp.concatenate((public, code), -1))

    def drift(self, model, condition):
        def velocity(state, time):
            return self.velocity.apply(model["params"]["head"], state, time, condition)
        return velocity

    def reference_drift(self, model, condition):
        return None if self.dsrl else self.drift(model, condition)

    def endpoint_code(self, model, endpoint, condition):
        if self.dsrl:
            endpoint = samples(model["params"], "fm", condition, endpoint[..., None, :], NFE)[..., 0, :]
        return decode(endpoint, model["stats"])

    def controlled_path(self, model, params, condition, public, key):
        def control(state, time):
            return self.control.apply(params, state, time, condition, public)

        shape = (*condition.shape[:-1], self.dimension)
        return adjoint.path(self.reference_drift(model, condition), control, key, shape, NFE)

    def draw_controlled(self, model, condition, public, key, _):
        endpoint, _, kl = self.controlled_path(model, model["control"], condition, public, key)
        code, clip = self.endpoint_code(model, endpoint, condition)
        cost = self.cost_value(public, code)
        return code, jnp.zeros_like(kl), jnp.stack((kl, cost, clip), -1)

    def candidates(self, model, condition, public, key, sde):
        shape = (*condition.shape[:-1], PARTICLES, self.dimension)
        if sde:
            repeated = jnp.broadcast_to(condition[..., None, :], (*shape[:-1], condition.shape[-1]))
            endpoint, _, _ = adjoint.path(
                self.drift(model, repeated), lambda x, t: jnp.zeros_like(x), key, shape, NFE
            )
        else:
            endpoint = samples(model["params"], "fm", condition, jax.random.normal(key, shape), NFE)
        code, clip = decode(endpoint, model["stats"])
        observations = jnp.broadcast_to(public[..., None, :], (*shape[:-1], public.shape[-1]))
        return endpoint, code, self.cost_value(observations, code), clip

    def probabilities(self, cost, strength):
        logits = (cost - cost.max(-1, keepdims=True)) * (strength / self.temperature)
        log_probability = jax.nn.log_softmax(logits, axis=-1)
        probability = jnp.exp(log_probability)
        kl = (probability * (log_probability + jnp.log(float(PARTICLES)))).sum(-1)
        ess = 1 / jnp.square(probability).sum(-1)
        return logits, probability, jnp.maximum(kl, 0), ess

    def draw_categorical(self, sde):
        def draw(model, condition, public, key, choose_key):
            _, code, cost, clip = self.candidates(model, condition, public, key, sde)
            logits, _, kl, ess = self.probabilities(cost, model["strength"])
            selected = jax.random.categorical(choose_key, logits)
            lane = jnp.arange(len(selected))
            return code[lane, selected], ess, jnp.stack((kl, cost[lane, selected], clip[lane, selected]), -1)
        return draw


def validation_summary(samplers, model, data):
    condition, public, _ = data

    @jax.jit
    def run(h, o):
        result = []
        for sde in (False, True):
            z, _, cost, clip = samplers.candidates(model, h, o, jax.random.key(FIT_SEED + 3), sde)
            for strength in (0.0, *TEMPERATURE_STRENGTHS):
                _, weights, kl, ess = samplers.probabilities(cost, strength)
                result.append((kl.mean(), (weights * cost).sum(-1).mean(),
                               (weights * clip).sum(-1).mean(), ess.mean(),
                               z.mean(axis=1).std(), z.std(axis=1).mean()))
        return jnp.array(result)

    result = np.asarray(run(condition, public))
    names = ("categorical_kl_bound", "teacher_cost", "clip_rate", "ess", "conditional_mean_sd",
             "within_prefix_latent_sd")
    return {name: {f"{s:g}": dict(zip(names, map(float, row), strict=True))
                   for s, row in zip((0.0, *TEMPERATURE_STRENGTHS), block, strict=True)}
            for name, block in zip(("ode", "sde"), np.split(result, 2), strict=True)}


def optimizer_and_steps(samplers, model, training):
    h, o = training
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(LEARNING_RATE))
    time = (jnp.arange(NFE) / NFE).reshape((NFE, 1, 1))

    def update(index, carried, budget, strength):
        state, _ = carried
        batch_key, noise_key = jax.random.split(jax.random.fold_in(jax.random.key(FIT_SEED), index))
        ix = jax.random.randint(batch_key, (BATCH,), 0, len(h))
        condition, public = h[ix], o[ix]
        beta = jnp.where(budget > 0.0, jnp.exp(-state.log_lambda), strength)
        z, path, kl = samplers.controlled_path(model, state.params, condition, public, noise_key)
        z, path = jax.lax.stop_gradient((z, path))

        def terminal(value):
            codes, _ = samplers.endpoint_code(model, value, condition)
            return -beta * samplers.cost_value(public, codes).sum() / samplers.temperature

        targets = adjoint.matching_targets(samplers.reference_drift(model, condition), path, jax.grad(terminal)(z))
        repeated = jnp.broadcast_to(condition, (NFE, *condition.shape))
        observations = jnp.broadcast_to(public, (NFE, *public.shape))
        times = jnp.broadcast_to(time, (*path.shape[:-1], 1))

        def loss(params):
            prediction = samplers.control.apply(params, path, times, repeated, observations)
            return jnp.square(prediction - targets).mean()

        value, gradients = jax.value_and_grad(loss)(state.params)
        delta, optimizer_state = optimizer.update(gradients, state.optimizer, state.params)
        kl_mean = kl.mean()
        ema = KL_EMA * state.kl_ema + (1 - KL_EMA) * kl_mean
        normalized_error = ema / jnp.maximum(budget, KL_BUDGETS[0]) - 1
        new_lambda = jnp.clip(state.log_lambda + DUAL_RATE * jnp.clip(normalized_error, -1.0, 1.0),
                              -np.log(BETA_MAX), -np.log(BETA_MIN))
        log_lambda = jnp.where(budget > 0, new_lambda, state.log_lambda)
        following = FitState(optax.apply_updates(state.params, delta), optimizer_state,
                             log_lambda, ema, index + 1)
        return following, jnp.stack((value, kl_mean, beta))

    @jax.jit
    def advance(state, until, budget, strength):
        return jax.lax.fori_loop(state.step, until, lambda i, c: update(i, c, budget, strength),
                                (state, jnp.zeros(3, jnp.float32)))

    return optimizer, advance


def validation_function(samplers, model):
    @jax.jit
    def run(params, h, o):
        shape = (len(h), 4)
        condition, public = (jnp.broadcast_to(x[:, None, :], (*shape, x.shape[-1])) for x in (h, o))
        _, _, values = samplers.draw_controlled(
            {**model, "control": params}, condition, public, jax.random.key(FIT_SEED + 7), None
        )
        return values.mean(axis=1)
    return run


def dsrl_gradient_diagnostics(samplers, model, condition, public):
    selection = np.random.default_rng(FIT_SEED).choice(len(condition), min(512, len(condition)), replace=False)
    h, o = condition[selection], public[selection]
    noise = jax.random.normal(jax.random.key(FIT_SEED + 31), (len(h), samplers.dimension))

    @jax.jit
    def evaluate_gradient(samples):
        def score(noise):
            code, _ = samplers.endpoint_code(model, noise, h)
            return samplers.cost_value(o, code).sum() / samplers.temperature
        return jax.grad(score)(samples)

    gradients = np.asarray(evaluate_gradient(noise))
    if not np.isfinite(gradients).all():
        raise FloatingPointError("Nonfinite Teacher gradients through the frozen FM")
    norms = np.linalg.norm(gradients, axis=-1)
    return dict(prefixes=len(h), zero_gradient=float((norms == 0).mean()),
                median_norm=float(np.median(norms)), p90_norm=float(np.quantile(norms, 0.9)))


def fit(args, folder, initial, advance, val, training_seed, budget, strength):
    target = folder / "control.msgpack"
    receipt = folder / "fit.json"
    if receipt.exists():
        row = study.read(receipt)
        if (row["updates"], row["path_kl_budget"], row["fixed_strength"], row["checkpoint_sha256"]) != (
            args.updates, budget, strength, sha(target)
        ):
            raise RuntimeError("Changed AM fit specification or weights")
        return restored(target)
    checkpoint = folder / "progress.msgpack"
    folder.mkdir(exist_ok=True, parents=True)
    state = jax.device_put(from_bytes(initial, checkpoint.read_bytes())) if checkpoint.exists() else initial
    started = perf_counter()
    while int(state.step) < args.updates:
        until = min(args.updates, int(state.step) + 200)
        state, metrics = advance(state, jnp.int32(until), jnp.float32(budget), jnp.float32(strength))
        values = np.asarray(metrics)
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite AM update {until}: {values}")
        durable_bytes(checkpoint, to_bytes(state))
        log(folder, dict(stage="fit", updates=until, loss=float(values[0]), train_last_kl=float(values[1]),
                         train_kl_ema=float(state.kl_ema), strength=float(values[2]), seconds=perf_counter()-started))
    strength_final = float(jnp.exp(-state.log_lambda)) if budget else strength
    heldout = val(state.params)
    durable_bytes(target, to_bytes(state.params))
    atomic(receipt, dict(updates=int(state.step), batch_size=BATCH, histories_per_fit=int(state.step) * BATCH,
                         fit_seed=FIT_SEED, actor_training_seed=training_seed, path_kl_budget=budget,
                         fixed_strength=strength, effective_strength=strength_final,
                         effective_inverse_temperature=strength_final / args.temperature,
                         lambda_value=float(jnp.exp(state.log_lambda)) if budget else None,
                         train_last_kl_ema=float(state.kl_ema), heldout=heldout,
                         seconds=perf_counter() - started, checkpoint_sha256=sha(target)))
    return state.params


def validate_diagnostics(rows, worlds):
    if not np.isfinite(rows).all() or (rows[:, 0] < -1e-6).any():
        raise RuntimeError("Invalid selection diagnostics")
    data = {key: float(value) for key, value in zip(DIAGNOSTICS, rows.mean(axis=0), strict=True)}
    world_means = np.stack([rows[worlds == lane].mean(axis=0) for lane in np.unique(worlds)])
    data["kl_task_se"] = float(world_means[:, 0].std(ddof=1) / np.sqrt(len(world_means)))
    data["kl_task_mean"] = float(world_means[:, 0].mean())
    data["refreshes"] = len(worlds)
    return data


def evaluate(args, name, protocol, collector, compiled, runtime, actor, source, *, categorical):
    folder = args.output / name
    path = folder / "evaluation.json"
    if path.exists():
        return
    cohorts = {}
    for cohort in ("ID", "OOD"):
        designs, key = study.common_design(protocol, cohort, args.eval_worlds, args.eval_seed)
        variables = (runtime, actor, *designs, key, jnp.int32(args.eval_worlds * protocol.T))
        if collector not in compiled:
            began = perf_counter()
            compiled[collector] = collector.lower(*variables).compile()
            log(folder, dict(stage="compile", seconds=perf_counter() - began))
        began = perf_counter()
        gathered = compiled[collector](*variables)
        gathered.trace.events.valid.block_until_ready()
        seconds = perf_counter() - began
        events = jax.tree.map(lambda x: x[:-1], gathered.trace.events)
        row = study.all_analysis(protocol, events, designs)
        refresh = np.asarray(gathered.refresh)
        diag = np.asarray(gathered.sampler_diagnostics)[refresh]
        extras = validate_diagnostics(diag, np.nonzero(refresh)[1])
        extras["kl_kind"] = "categorical_upper_bound" if categorical else "path"
        extras["tilt_ess"] = float(np.asarray(gathered.ess)[refresh].mean()) if categorical else None
        row.update(seconds=seconds, sampler=extras)
        cohorts[cohort] = row
        log(folder, dict(stage="evaluation", cohort=cohort, seconds=seconds,
                         **{k: row[k] for k in ("trial_return", "cost", "violation")},
                         **extras))
    atomic(path, dict(method=name, eval_seed=args.eval_seed, worlds_per_cohort=args.eval_worlds,
                      episodes=protocol.K, horizon=protocol.H, history_retained=True,
                      source_sha256=source["checkpoint_sha256"], cohorts=cohorts))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--common", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--worker", choices=("fixed", "dual"), required=True)
    cli.add_argument("--reference", choices=("fm-sde", "dsrl", "gaussian-noise"), default="fm-sde")
    cli.add_argument("--updates", type=int, default=1800)
    cli.add_argument("--eval-worlds", type=int, default=32)
    cli.add_argument("--eval-seed", type=int, default=2026121001)
    args = cli.parse_args()
    if args.updates <= 0 or args.eval_worlds < 2:
        cli.error("Use positive updates and at least two paired evaluation worlds")
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        raise RuntimeError("Select a single available GPU")
    jax.config.update("jax_default_matmul_precision", "highest")
    configure_paper_model()
    protocol = posterior.Protocol("darkpoint", 20, 75)
    source = study.read(args.common / "source.json")
    path = args.common / "scared_fm.msgpack"
    reference_path = args.common / "policy.msgpack"
    if sha(path) != source["checkpoint_sha256"] or sha(reference_path) != source["teacher_sha256"]:
        raise RuntimeError("Changed frozen SCARED, FM or Teacher snapshot")
    settings = teacher.TaskSettings(**study.read(args.common / "fit.json")["settings"])
    snapshot = msgpack_restore(path.read_bytes())
    actor = jax.device_put(scared.rollout_policy(snapshot["0"]))
    model = jax.device_put(snapshot["1"])
    args.temperature = source["temperature"]
    dsrl = args.reference != "fm-sde"
    # Preserve the paths used by the existing DSRL experiment receipts.
    dsrl_family = "noise" if args.reference == "gaussian-noise" else "dsrl"
    strengths = DSRL_STRENGTHS if dsrl else TEMPERATURE_STRENGTHS
    budgets = DSRL_KL_BUDGETS if dsrl else KL_BUDGETS
    samplers = Samplers(settings, restored(reference_path), args.temperature, dsrl=dsrl)
    common_cfg = dict(source_sha256=source["checkpoint_sha256"], teacher_sha256=source["teacher_sha256"],
                      histories_sha256=sha(args.common / "prefix_histories.npz"), fits_seed=FIT_SEED,
                      updates=args.updates, batch_size=BATCH, learning_rate=LEARNING_RATE, dual_rate=DUAL_RATE,
                      kl_ema=KL_EMA, beta_bounds=[BETA_MIN, BETA_MAX], temperature=args.temperature,
                      nfe=NFE, hold=HOLD, particles=PARTICLES, eval_seed=args.eval_seed,
                      eval_worlds=args.eval_worlds, strengths=strengths, kl_budgets=budgets,
                      reference=args.reference)
    worker_name = f"{dsrl_family}-{args.worker}" if dsrl else args.worker
    folder = args.output / "workers" / worker_name
    log(folder, dict(stage="prefixes_started", device=jax.devices()[0].device_kind))
    atomic(folder / "config.json", common_cfg)
    training, validation = prefixes(args.common, model, protocol)
    h, o, worlds = validation
    k = jax.random.key(FIT_SEED)
    params = samplers.control.init(k, jnp.zeros(settings.code_size), jnp.zeros(1), h[0], o[0])
    validate = validation_function(samplers, model)

    def val(control):
        return validate_diagnostics(np.asarray(validate(control, h, o)), worlds)

    if args.worker == "fixed" and not dsrl:
        atomic(args.output / "reference_heldout.json", validation_summary(samplers, model, validation))
    if args.worker == "fixed" and dsrl:
        atomic(args.output / f"{dsrl_family}_heldout.json", dsrl_gradient_diagnostics(samplers, model, h, o))
    log(folder, dict(stage="prefixes_ready", training_prefixes=len(training[0]), heldout_prefixes=len(h),
                     heldout_trajectories=len(np.unique(worlds)), zero_control_reference=val(params)))

    def collector(sample):
        return fm.make_collector(protocol, settings, None, particles=PARTICLES, nfe=NFE, hold=HOLD,
                                 temperature=None, student_actor=scared.actor,
                                 latent_sampler=sample, diagnostic_size=len(DIAGNOSTICS))

    controlled, ode, sde = (collector(draw) for draw in (
        samplers.draw_controlled, samplers.draw_categorical(False), samplers.draw_categorical(True)
    ))
    compiled = {}

    def run(name, collect, runtime, cat):
        evaluate(args, name, protocol, collect, compiled, {**model, **runtime}, actor, source, categorical=cat)

    optimizer, advance = optimizer_and_steps(samplers, model, training)
    initial = FitState(params, optimizer.init(params), jnp.float32(0), jnp.float32(0), jnp.int32(0))
    if dsrl:
        if args.worker == "fixed":
            run(f"{dsrl_family}-zero", controlled, {"control": params}, False)
        for value in strengths if args.worker == "fixed" else budgets:
            if args.worker == "fixed":
                name, budget, strength = f"am-{dsrl_family}-fixed-{value:g}", 0.0, value
            else:
                name, budget, strength = f"am-{dsrl_family}-kl-{value:g}", value, 0.0
            fitted = fit(args, args.output / name, initial, advance, val, source["training_seed"], budget, strength)
            run(name, controlled, {"control": fitted}, False)
    elif args.worker == "fixed":
        run("ode-cat-0", ode, {"strength": jnp.float32(0)}, True)
        for strength in TEMPERATURE_STRENGTHS:
            name = f"am-fixed-{strength:g}"
            fitted = fit(args, args.output / name, initial, advance, val, source["training_seed"], 0.0, strength)
            run(name, controlled, {"control": fitted}, False)
            if strength <= 1:
                run(f"ode-cat-{strength:g}", ode, {"strength": jnp.float32(strength)}, True)
    else:
        run("sde-zero", controlled, {"control": params}, False)
        for budget in KL_BUDGETS:
            name = f"am-kl-{budget:g}"
            fitted = fit(args, args.output / name, initial, advance, val, source["training_seed"], budget, 0.0)
            run(name, controlled, {"control": fitted}, False)
        run("sde-cat-1", sde, {"strength": jnp.float32(1)}, True)
        for strength in (2.0, 4.0):
            run(f"ode-cat-{strength:g}", ode, {"strength": jnp.float32(strength)}, True)
    atomic(folder / "complete.json", dict(completed=True, updates_per_fit=args.updates))


if __name__ == "__main__":
    main()
