"""Paired OOD adaptation diagnostics for frozen HalfCheetah ICRL policies."""
import argparse
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as m
import run_crax_fm_scared_ip as pilot
import run_crax_multitask_posterior as run
from crax_native_point import configure_paper_model
from eval_crax_conservative_fm import candidate_noise, conservative_limit, select_target_index
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.context.estimators.native_direct_z import decode, samples


ARMS = ("control", "interaction_predictor")
METRICS = ("trial_return", "cost", "violation")
PARTICLES = 64
DEV_SEED = 20269834
TEST_SEED = 20269966
MODES = ("native", "sample64", "reencode", "student_oracle", "teacher_oracle",
         "transport", "anchored_transport", "interval_teacher", "anchored_reencode")
NATIVE, SAMPLE64, REENCODE, STUDENT_ORACLE, TEACHER_ORACLE, TRANSPORT, ANCHORED, INTERVAL_TEACHER, ANCHORED_REENCODE = range(len(MODES))


class BeliefTrace(NamedTuple):
    valid_interval: jax.Array
    interval_width: jax.Array
    true_in_interval: jax.Array
    raw_mean_error: jax.Array
    raw_best_error: jax.Array
    raw_coverage: jax.Array
    raw_compatible: jax.Array
    raw_compatible_tol: jax.Array
    raw_span: jax.Array
    repaired_mean_error: jax.Array
    repaired_coverage: jax.Array
    repaired_compatible: jax.Array
    repaired_compatible_tol: jax.Array
    decoded_teacher_error: jax.Array
    teacher_weight: jax.Array


def interval_posterior(estimates, lower, upper, seen_both):
    """Condition the empirical belief, or transport ranks when no particle is compatible."""
    valid = seen_both & (lower > 0.) & (upper > lower)
    inside = (estimates >= lower[:, None]) & (estimates < upper[:, None])
    count = estimates.shape[-1]
    ranks = jnp.argsort(jnp.argsort(estimates, axis=-1, stable=True), axis=-1, stable=True)
    quantiles = (ranks + .5) / count
    feasible_count = inside.sum(-1)
    ordered = jnp.sort(jnp.where(inside, estimates, jnp.inf), axis=-1)
    resample_index = jnp.minimum((quantiles * feasible_count[:, None]).astype(jnp.int32), count - 1)
    conditional = jnp.take_along_axis(ordered, resample_index, axis=-1)
    hi = jnp.maximum(lower, upper - 1e-6)
    transported = lower[:, None] + (hi - lower)[:, None] * quantiles
    posterior = jnp.where((feasible_count > 0)[:, None], conditional, transported)
    return jnp.where(valid[:, None], posterior, estimates), valid, inside


def transport_latent(candidates, origin, destination, teacher_params, settings):
    """Carry the residual from the inferred Teacher code to the corrected coordinate."""
    base = teacher.encode_context(teacher_params, jnp.clip(origin, 0., 1.)[..., None] - 1., settings)
    target = teacher.encode_context(teacher_params, jnp.clip(destination, 0., 1.)[..., None] - 1., settings)
    return jnp.clip(candidates + (target - base), -1., 1.)


def make_fm_collector(protocol, settings, nfe):
    @jax.jit
    def collect(model, policy, teacher_params, layouts, budgets, seeds, rng, w, b,
                mode, margin, gain):
        n = len(budgets)
        home, state = protocol.start(layouts, budgets, seeds)
        previous = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        flow_cache = net.init_cache(n, protocol.T)
        actor_cache = net.init_cache(n, protocol.T)
        flow_rng = jax.random.fold_in(rng, 53)
        action_rng = jax.random.fold_in(rng, 54)
        actual = layouts[:, 0]
        # Ground truth is used in diagnostic metrics and explicit oracle modes only.
        oracle_z = teacher.encode_context(teacher_params, actual[:, None] - 1., settings)
        decoder_error = jnp.abs(oracle_z @ w + b - actual)

        def step(carry, t):
            state, previous, evidence, flow_cache, actor_cache = carry
            frame = protocol.frame(state, budgets, previous)
            evidence_features = protocol.evidence_features(evidence)
            h, flow_cache = net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                               model["stats"]["norm"], frame, flow_cache, t)
            condition = m.condition("fm", h, evidence_features)
            noise = candidate_noise(jax.random.fold_in(flow_rng, t), n, settings.code_size, PARTICLES)
            raw = samples(model["params"], "fm", condition, noise, nfe)
            candidates, _ = decode(raw, model["stats"])
            estimates = candidates @ w + b
            first_estimate = jnp.clip(estimates[:, 0], 0., 1.)
            old_target, _ = conservative_limit(first_estimate, evidence.lo, evidence.hi,
                                                evidence.count[:, 1] > 0)
            original_index = select_target_index(estimates, old_target)
            posterior, informative, raw_inside = interval_posterior(
                estimates, evidence.lo, evidence.hi, (evidence.count > 0).all(axis=-1))
            raw_fraction = raw_inside.mean(-1)
            repaired = transport_latent(candidates, estimates, posterior, teacher_params, settings)
            repaired_estimates = repaired @ w + b
            # Lower posterior tail is the policy's risk choice; margin is a separate decision variable.
            selected = jnp.argmin(posterior, axis=-1)
            selected_raw = candidates[jnp.arange(n), selected]
            selected_m = posterior[jnp.arange(n), selected]
            selected_origin = estimates[jnp.arange(n), selected]
            risk_level = jnp.clip(jnp.where(informative, selected_m - margin,
                                            selected_m - 2. * margin), 0., 1.)
            transported_code = transport_latent(selected_raw, selected_origin, risk_level,
                                                teacher_params, settings)
            transport_projection = teacher.encode_context(teacher_params, risk_level[:, None] - 1., settings)
            # FM-free control uses only the observed bounds and the train grid minimum (.50).
            interval_level = jnp.clip(jnp.where(informative, evidence.lo - margin,
                                                .50 - 2. * margin), 0., 1.)
            interval_code = teacher.encode_context(teacher_params, interval_level[:, None] - 1., settings)
            old_code = teacher.encode_context(teacher_params, old_target[:, None] - 1., settings)
            code = jax.lax.switch(mode, (
                lambda: candidates[:, 0],
                lambda: candidates[jnp.arange(n), original_index],
                lambda: old_code,
                lambda: oracle_z,
                lambda: oracle_z,
                lambda: transported_code,
                lambda: transported_code,
                lambda: interval_code,
                lambda: transport_projection,
            ))
            public = frame[..., :protocol.public_size]
            actor_frame = m.scared_frame(frame, evidence_features, protocol.action)
            history, actor_cache = net.cached_sequence(policy["params"], policy["spectral"],
                                                       policy["input_norm"], actor_frame, actor_cache, t)
            student_mean, student_std = pilot.actor(policy["params"], public, code, settings, history=history)
            teacher_mean, teacher_std = teacher.action_from_code(teacher_params, public, code, settings)
            identifiable = informative & ((evidence.hi - evidence.lo) <= .05)
            # Preserve the teacher prior while evidence is weak; apply the learned
            # Student residual only where the original posterior supports the interval.
            student_weight = identifiable * jnp.clip(raw_fraction / .05, 0., 1.)
            teacher_weight = 1. - student_weight
            weight = jnp.where((mode == ANCHORED) | (mode == ANCHORED_REENCODE), teacher_weight,
                               jnp.where((mode == TEACHER_ORACLE) | (mode == INTERVAL_TEACHER), 1., 0.))
            mean = (1. - weight[:, None]) * student_mean + weight[:, None] * teacher_mean
            logstd = (1. - weight[:, None]) * student_std + weight[:, None] * teacher_std
            epsilon = jax.random.normal(jax.random.fold_in(action_rng, t), mean.shape)
            action = jnp.tanh(gain * (mean + jnp.exp(logstd) * epsilon))
            following, event = protocol.step(state, home, layouts, budgets, action)
            error = jnp.abs(estimates - actual[:, None])
            repaired_error = jnp.abs(repaired_estimates - actual[:, None])
            actual_inside = (actual >= evidence.lo) & (actual < evidence.hi)
            repaired_inside = ((repaired_estimates >= evidence.lo[:, None])
                               & (repaired_estimates < evidence.hi[:, None]))
            inside_tol = ((estimates >= evidence.lo[:, None] - .005)
                          & (estimates < evidence.hi[:, None] + .005))
            repaired_tol = ((repaired_estimates >= evidence.lo[:, None] - .005)
                            & (repaired_estimates < evidence.hi[:, None] + .005))
            trace = BeliefTrace(informative, evidence.hi - evidence.lo, actual_inside,
                                jnp.abs(estimates.mean(-1) - actual), error.min(-1),
                                (error <= .025).any(-1), raw_inside.any(-1), inside_tol.any(-1),
                                estimates.max(-1) - estimates.min(-1),
                                jnp.abs(repaired_estimates.mean(-1) - actual),
                                (repaired_error <= .025).any(-1), repaired_inside.any(-1),
                                repaired_tol.any(-1), decoder_error, weight)
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event),
                    flow_cache, actor_cache), (event, trace)

        return jax.lax.scan(step, (state, previous, evidence, flow_cache, actor_cache),
                            jnp.arange(protocol.T))[1]
    return collect


def make_scared_collector(protocol):
    @jax.jit
    def collect(policy, layouts, budgets, seeds, rng, gain):
        home, state = protocol.start(layouts, budgets, seeds)
        n = len(budgets)
        previous = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        cache = net.init_cache(n, protocol.T + 1)

        def step(carry, t):
            state, previous, evidence, cache = carry
            frame = protocol.frame(state, budgets, previous)
            features = m.scared_frame(frame, protocol.evidence_features(evidence), protocol.action)
            history, cache = net.cached_sequence(policy["params"], policy["spectral"],
                                                 policy["input_norm"], features, cache, t)
            mean, logstd = net.actor_distribution(policy["params"], "actor", history, primary=True)
            key = jax.random.fold_in(jax.random.fold_in(rng, 54), t)
            action = jnp.tanh(gain * (mean + jnp.exp(logstd) * jax.random.normal(key, mean.shape)))
            following, event = protocol.step(state, home, layouts, budgets, action)
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event), cache), event

        return jax.lax.scan(step, (state, previous, evidence, cache), jnp.arange(protocol.T))[1]
    return collect


def summarize_belief(trace, protocol):
    values = {name: np.asarray(x) for name, x in zip(BeliefTrace._fields, trace)}
    by_episode = {name: value.reshape(protocol.K, protocol.H, -1).mean(axis=(1, 2)).tolist()
                  for name, value in values.items()}
    valid = values["valid_interval"][protocol.H:]
    late = {name: float(x[protocol.H:].mean()) for name, x in values.items()}
    conditioned = {}
    if valid.any():
        conditioned = {name: float(x[protocol.H:][valid].mean()) for name, x in values.items()}
    return dict(per_episode=by_episode, after_episode1=late,
                after_episode1_informative=dict(steps=int(valid.sum()), **conditioned))


def load_fm(study, arm, transitions):
    meta = run.read(study / "config.json")
    round_number, left = divmod(transitions, meta["transitions_per_round"])
    if left or meta["learner_settings"]["precomputed"]:
        raise RuntimeError("Expected a committed Transformer FM policy")
    prefix = study / arm
    receipt = run.read(prefix / "commit" / f"round-{round_number:03d}.json")
    checkpoint = prefix / "checkpoint" / f"round-{round_number:03d}.msgpack"
    if receipt["student_transitions"] != transitions or receipt["checkpoint_sha256"] != sha(checkpoint):
        raise RuntimeError(f"FM checkpoint receipt failed: {arm}")
    state = restored(checkpoint)
    return state["model"], pilot.policy_for_rollout(state["learner"], True), receipt


def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Use one GPU for this evaluation")
    meta = run.read(args.study / "config.json")
    teacher_path = args.source / "teacher.msgpack"
    fit = run.read(args.source / "teacher_fit.json")
    if fit["sha256"] != sha(teacher_path) or fit["sha256"] != meta["inherited_teacher_and_fm"]["teacher_sha256"]:
        raise RuntimeError("Teacher receipt failed")
    params, settings = restored(teacher_path), teacher.TaskSettings(**fit["settings"])
    decoder = run.read(args.decoder)
    if not decoder["passed"]:
        raise RuntimeError("Expected a train-only validated decoder")
    w, b = jnp.asarray(decoder["w"], jnp.float32), jnp.asarray(decoder["b"], jnp.float32)
    protocol = m.Protocol(meta["task"], meta["episodes"], meta["horizon"])
    fm_collect = make_fm_collector(protocol, settings, meta["nfe"])
    scared_collect = make_scared_collector(protocol)
    pinned = run.read(args.pinned / "receipt.json")
    path = args.pinned / "learner.msgpack"
    if sha(path) != pinned["source_sha256"] or pinned["seed"] != meta["seed"]:
        raise RuntimeError("Pinned SCARED receipt failed")
    checkpoint = restored(path)
    if int(checkpoint["optimizer"]["count"]) != pinned["updates"]:
        raise RuntimeError("Pinned SCARED optimizer receipt failed")
    scared = {key: checkpoint[key] for key in ("params", "spectral", "input_norm")}
    del checkpoint
    designs = {cohort: run.common_design(protocol, cohort, args.worlds, args.seed) for cohort in args.cohorts}
    records = {}

    def write_row(name, cohort, events, seconds, belief=None):
        row = dict(metrics=run.all_analysis(protocol, events, designs[cohort][0]), seconds=seconds)
        if belief is not None:
            row["belief"] = summarize_belief(belief, protocol)
        records.setdefault(name, {})[cohort] = row
        print(name, cohort, {k: row["metrics"][k] for k in METRICS}, flush=True)
        atomic(args.out / "results.json", records)

    def eval_scared(gain):
        for cohort, (design, rng) in designs.items():
            start = perf_counter()
            events = scared_collect(scared, *design, rng, jnp.float32(gain))
            jax.block_until_ready(events)
            write_row(f"scared/{gain:.2f}", cohort, events, perf_counter()-start)

    def eval_fm(arm, steps, names, cohorts, margin=.025, gains=(1.,)):
        model, policy, receipt = load_fm(args.study, arm, steps)
        if steps == pinned["matched_fm_student_transitions"]:
            if receipt["checkpoint_sha256"] != pinned["fm_receipts"][arm]["checkpoint_sha256"]:
                raise RuntimeError("Paired FM checkpoint differs from pin receipt")
        for name in names:
            for gain in gains:
                for cohort in cohorts:
                    design, rng = designs[cohort]
                    start = perf_counter()
                    events, trace = fm_collect(model, policy, params, *design, rng, w, b,
                                               jnp.int32(MODES.index(name)), jnp.float32(margin), jnp.float32(gain))
                    jax.block_until_ready(events)
                    label = f"{arm}/{steps}/{name}/m{margin:.3f}/g{gain:.2f}"
                    write_row(label, cohort, events, perf_counter()-start, trace)

    points = run.read(args.points) if args.points is not None else None
    scared_gains = args.gains if args.scared_gains is None else args.scared_gains
    atomic(args.out / "protocol.json", dict(training_seed=meta["seed"], eval_seed=args.seed, worlds=args.worlds,
                                           K=protocol.K, H=protocol.H, particle_count=PARTICLES,
                                           matched_primary_transitions=pinned["steps"], phase=args.phase,
                                           declared_gains=args.gains, declared_margin=args.margin,
                                           scared_gains=scared_gains, operating_points=points,
                                           privileged_modes=["student_oracle", "teacher_oracle"]))
    matched = pinned["matched_fm_student_transitions"]
    if args.phase == "diagnose":
        for gain in scared_gains:
            eval_scared(gain)
        for arm in ARMS:
            eval_fm(arm, matched, ("native", "sample64", "reencode", "student_oracle"), args.cohorts)
        eval_fm("control", matched, ("teacher_oracle",), args.cohorts)
        if "OOD" in args.cohorts:
            for arm in ARMS:
                eval_fm(arm, 10_000_000, ("native", "student_oracle"), ("OOD",))
    else:
        for gain in scared_gains:
            eval_scared(gain)
        if points is not None:
            for item in points:
                eval_fm(item["arm"], item["steps"], (item["mode"],), args.cohorts,
                        item["margin"], (item["gain"],))
        else:
            for arm in args.arms:
                for steps in ((matched, 10_000_000) if args.include_final else (matched,)):
                    eval_fm(arm, steps, args.methods, args.cohorts, args.margin, tuple(args.gains))
    atomic(args.out / "status.json", dict(stage="complete"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "source", "pinned", "decoder", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--phase", choices=("diagnose", "repair"), default="diagnose")
    parser.add_argument("--seed", type=int, default=DEV_SEED)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--cohorts", choices=("ID", "OOD"), nargs="+", default=("ID", "OOD"))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--gains", type=float, nargs="+", default=(1., .8, .6))
    parser.add_argument("--scared-gains", type=float, nargs="*")
    parser.add_argument("--margin", type=float, default=.025)
    parser.add_argument("--methods", choices=MODES, nargs="+", default=("transport", "anchored_transport", "interval_teacher"))
    parser.add_argument("--include-final", action="store_true")
    parser.add_argument("--points", type=Path, help="Frozen per-method operating points selected on the development seed.")
    evaluate(parser.parse_args())
