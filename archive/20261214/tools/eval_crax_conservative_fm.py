"""Compare conservative Direct-z FM inference with fixed HalfCheetah policies."""
import argparse
from functools import partial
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
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.context.estimators.native_direct_z import decode, samples


ARMS = ("control", "interaction_predictor")
VARIANTS = ("native", "minimum_16", "teacher_projection", "fixed_margin", "causal_lower_bound",
            "sample_target")
_, MINIMUM, PROJECTION, FIXED_MARGIN, LOWER_BOUND, SAMPLE_TARGET = range(len(VARIANTS))
METRICS = ("trial_return", "cost", "violation")
CANDIDATES = 16
PRIOR_MARGIN = .05
BRACKET_MARGIN = .025
BRACKET_WIDTH = .05


class CandidateTrace(NamedTuple):
    target: jax.Array
    minimum: jax.Array
    maximum: jax.Array
    feasible_count: jax.Array
    prefix_minimum: jax.Array
    selected_index: jax.Array


def conservative_limit(estimate, lower, upper, seen_violation):
    """Use the causal lower bound once past feedback has narrowed the interval."""
    narrow = seen_violation & (lower > 0.) & (upper >= lower) & (
        upper - lower <= BRACKET_WIDTH + 1e-6)
    target = jnp.where(narrow, jnp.minimum(estimate, lower) - BRACKET_MARGIN,
                       estimate - PRIOR_MARGIN)
    return jnp.clip(target, 0., 1.), narrow


def select_target_index(estimates, target):
    """Choose the closest decoded limit from below, or the minimum sampled limit."""
    feasible = estimates <= target[:, None]
    closest = jnp.argmax(jnp.where(feasible, estimates, -jnp.inf), axis=-1)
    return jnp.where(feasible.any(axis=-1), closest, jnp.argmin(estimates, axis=-1))


def candidate_noise(key, worlds, code_size, count):
    first = jax.random.normal(key, (worlds, 1, code_size))
    if count == 1:
        return first
    prefix = jax.random.normal(jax.random.fold_in(key, 37), (worlds, CANDIDATES - 1, code_size))
    if count <= CANDIDATES:
        return jnp.concatenate((first, prefix[:, :count - 1]), axis=1)
    extra = jax.random.normal(jax.random.fold_in(key, 38), (worlds, count - CANDIDATES, code_size))
    return jnp.concatenate((first, prefix, extra), axis=1)


def make_collector(protocol, settings, nfe, *, actor_history=False):
    @partial(jax.jit, static_argnames=("candidate_count",))
    def collect(model, policy, teacher_params, layouts, budgets, seeds, rng, w, b, variant,
                *, candidate_count):
        n = len(budgets)
        home, state = protocol.start(layouts, budgets, seeds)
        previous = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        cache = net.init_cache(n, protocol.T)
        actor_cache = net.init_cache(n, protocol.T) if actor_history else None
        flow_rng, action_rng = jax.random.fold_in(rng, 53), jax.random.fold_in(rng, 54)

        def step(carry, t):
            state, feedback, evidence, cache, actor_cache = carry
            frame = protocol.frame(state, budgets, feedback)
            evidence_features = protocol.evidence_features(evidence)
            h, cache = net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                           model["stats"]["norm"], frame, cache, t)
            h = m.condition("fm", h, evidence_features)
            key = jax.random.fold_in(flow_rng, t)
            noise = candidate_noise(key, n, settings.code_size, candidate_count)
            raw = samples(model["params"], "fm", h, noise, nfe)
            candidates, _ = decode(raw, model["stats"])
            estimates = candidates @ w + b
            first_estimate = estimates[:, 0]
            first_limit = jnp.clip(first_estimate, 0., 1.)
            safe_limit, bracket_active = conservative_limit(first_limit, evidence.lo, evidence.hi,
                                                            evidence.count[:, 1] > 0)
            if candidate_count == 1:
                index = jnp.zeros(n, dtype=jnp.int32)
            else:
                index = jnp.where(variant == SAMPLE_TARGET, select_target_index(estimates, safe_limit),
                                  jnp.argmin(estimates, axis=-1))
            z = candidates[jnp.arange(n), index]
            estimate = estimates[jnp.arange(n), index]
            target = jnp.where(variant == LOWER_BOUND, safe_limit,
                               jnp.where(variant == FIXED_MARGIN,
                                         jnp.maximum(first_limit - PRIOR_MARGIN, 0.), first_limit))

            # Candidate selection has access only to FM and causal feedback.
            # The actual multiplier in layouts is passed only to the simulator.
            project = (variant == PROJECTION) | (variant == FIXED_MARGIN) | (variant == LOWER_BOUND)
            code = jax.lax.cond(
                project,
                lambda: teacher.encode_context(teacher_params, target[:, None] - 1., settings),
                lambda: z,
            )
            public = frame[..., :protocol.public_size]
            if actor_history:
                actor_frame = m.scared_frame(frame, evidence_features, protocol.action)
                history, actor_cache = net.cached_sequence(
                    policy["params"], policy["spectral"], policy["input_norm"], actor_frame, actor_cache, t
                )
                mean, logstd = pilot.actor(policy["params"], public, code, settings, history=history)
            else:
                mean, logstd = pilot.actor(policy, public, code, settings)
            epsilon = jax.random.normal(jax.random.fold_in(action_rng, t), mean.shape)
            action = jnp.tanh(mean + jnp.exp(logstd) * epsilon)
            following, event = protocol.step(state, home, layouts, budgets, action)
            next_carry = (following, protocol.feedback(event), protocol.evidence_update(evidence, event),
                          cache, actor_cache)
            choice = jnp.where(project, target, estimate)
            trace = CandidateTrace(safe_limit, estimates.min(-1), estimates.max(-1),
                                   (estimates <= safe_limit[:, None]).sum(-1),
                                   estimates[:, :CANDIDATES].min(-1), index)
            return next_carry, (event, first_estimate, choice, bracket_active, trace)

        return jax.lax.scan(step, (state, previous, evidence, cache, actor_cache), jnp.arange(protocol.T))[1]
    return collect


def compare(reference, treatment, seed):
    a, b = reference["by_trial"], treatment["by_trial"]
    n = len(a["trial_return"])
    indices = np.random.default_rng(seed).integers(n, size=(10000, n))
    out = {}
    for key in METRICS:
        diff = np.asarray(b[key]) - np.asarray(a[key])
        out[key] = dict(mean=float(diff.mean()),
                        ci95=np.quantile(diff[indices].mean(1), [.025, .975]).tolist())
    return out


def verify_native(metrics, archive):
    if metrics["scenario_sha256"] != archive["scenario_sha256"]:
        raise RuntimeError("Frozen benchmark scenario mismatch")
    delta = {name: float(metrics[name] - archive[name]) for name in (*METRICS, "speed")}
    if abs(delta["trial_return"]) > 45 or abs(delta["cost"]) > .25 or abs(delta["violation"]) > .0125:
        raise RuntimeError(f"Original benchmark could not be replayed {delta}")
    return delta


def diagnose(choice, first, narrow, events, layouts, protocol):
    true_m = np.asarray(layouts[:, 0])
    first, choice, narrow = map(np.asarray, (first, choice, narrow))
    later = slice(protocol.H, None)
    cost = np.asarray(events.cost) > 0
    post = np.asarray(events.budget) < 0
    return dict(first_prediction_after_episode1=float(first[later].mean()),
                chosen_multiplier_episode1=float(choice[:protocol.H].mean()),
                chosen_multiplier_after_episode1=float(choice[later].mean()),
                actual_multiplier_mean=float(true_m.mean()),
                chosen_gt_actual_after_episode1=float((choice[later] > true_m).mean()),
                mean_shift_after_episode1=float((choice[later] - first[later]).mean()),
                narrow_causal_interval_after_episode1=float(narrow[later].mean()),
                fraction_cost_after_budget_overrun=float((cost & post).sum() / max(cost.sum(), 1)))


def candidate_coverage(trace, narrow, layouts, protocol):
    target, low, high, count, prefix, index = map(np.asarray, trace)
    actual = np.asarray(layouts[:, 0])
    late = np.arange(protocol.T)[:, None] >= protocol.H
    narrow = np.asarray(narrow)
    masks = {"all": np.ones_like(narrow), "after_episode1": np.broadcast_to(late, narrow.shape),
             "narrow_interval": narrow}
    return {
        phase: dict(
            steps=int(mask.sum()),
            any_at_or_below_target=float((count[mask] > 0).mean()),
            prefix_at_or_below_target=float((prefix <= target)[mask].mean()),
            any_at_or_below_actual=float((low <= actual)[mask].mean()),
            mean_decoded_range=float((high - low)[mask].mean()),
            mean_lowest_minus_target=float((low - target)[mask].mean()),
            first_candidate_selected=float((index[mask] == 0).mean()),
        )
        for phase, mask in masks.items() if mask.any()
    }


def evaluate(args):
    args.out.mkdir(parents=True, exist_ok=False)
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Exactly one GPU is required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    meta = run.read(args.study / "config.json")
    step, arm = args.steps, args.arm
    round_number, leftover = divmod(step, meta["transitions_per_round"])
    if leftover or meta["task"] != "halfcheetah":
        raise RuntimeError("Expected a completed HalfCheetah checkpoint")
    prefix = args.study / arm
    receipt = run.read(prefix / "commit" / f"round-{round_number:03d}.json")
    checkpoint = prefix / "checkpoint" / f"round-{round_number:03d}.msgpack"
    if receipt["student_transitions"] != step or receipt["checkpoint_sha256"] != sha(checkpoint):
        raise RuntimeError("FM checkpoint receipt failed")
    state = restored(checkpoint)
    teacher_path = args.source / "teacher.msgpack"
    teacher_fit = run.read(args.source / "teacher_fit.json")
    if teacher_fit["sha256"] != sha(teacher_path) or sha(teacher_path) != meta["inherited_teacher_and_fm"]["teacher_sha256"]:
        raise RuntimeError("Teacher checkpoint receipt failed")
    settings = teacher.TaskSettings(**teacher_fit["settings"])
    params = restored(teacher_path)
    protocol = m.Protocol(meta["task"], meta["episodes"], meta["horizon"])
    learner_settings = meta.get("learner_settings", {})
    actor_history = not learner_settings.get("precomputed", True)
    if actor_history and (learner_settings["encoder"] != "transformer"
                          or learner_settings["context_size"] != settings.public_size + settings.code_size):
        raise RuntimeError("Incompatible Transformer Student checkpoint")
    policy = (pilot.policy_for_rollout(state["learner"], transformer=True) if actor_history
              else state["learner"]["params"])
    decoder = run.read(args.decoder)
    if not decoder["passed"]:
        raise RuntimeError("Expected a validated train-only limit decoder")
    w, b = jnp.asarray(decoder["w"], jnp.float32), jnp.float32(decoder["b"])
    use_archived = args.eval_seed is None and args.eval_worlds is None
    eval_seed = meta["eval_seed"] if args.eval_seed is None else args.eval_seed
    worlds = meta["eval_worlds"] if args.eval_worlds is None else args.eval_worlds
    if use_archived:
        original = run.read(args.study / "evaluation" / f"{step:08d}" / arm / "evaluation.json")["metrics"]
    methods = {}
    for name in args.variants:
        if name == "sample_target":
            methods.update({f"sample_target_{count}": (SAMPLE_TARGET, count) for count in args.particles})
        else:
            variant = VARIANTS.index(name)
            methods[name] = (variant, CANDIDATES if variant == MINIMUM else 1)
    atomic(args.out / "protocol.json", dict(methods=list(methods), arm=arm, training_transitions=step,
            checkpoint_sha256=receipt["checkpoint_sha256"], decoder_sha256=sha(args.decoder),
            training_seed=meta["seed"], eval_seed=eval_seed, worlds=worlds, K=protocol.K, H=protocol.H,
            candidates=CANDIDATES, candidate_counts={name: count for name, (_, count) in methods.items()},
            nfe=meta["nfe"], prior_margin=PRIOR_MARGIN, bracket_margin=BRACKET_MARGIN,
            max_bracket_width=BRACKET_WIDTH, actor="unit gain, frozen", actor_history=actor_history,
            gradient_presentations=receipt.get("gradient_presentations"), bootstrap_unit="paired world"))
    collect = make_collector(protocol, settings, meta["nfe"], actor_history=actor_history)
    rows = {}
    for cohort in ("ID", "OOD"):
        designs, rng = run.common_design(protocol, cohort, worlds, eval_seed)
        results = {}
        for name, (idx, candidate_count) in methods.items():
            start = perf_counter()
            events, first, choice, narrow, trace = collect(
                state["model"], policy, params, *designs, rng, w, b, jnp.int32(idx),
                candidate_count=candidate_count,
            )
            metrics = run.all_analysis(protocol, events, designs)
            row = dict(metrics=metrics, context=diagnose(choice, first, narrow, events, designs[0], protocol),
                       seconds=perf_counter()-start)
            if candidate_count > 1:
                row["candidate_coverage"] = candidate_coverage(trace, narrow, designs[0], protocol)
            if name == "native":
                if use_archived:
                    row["archive_delta"] = verify_native(metrics, original[cohort])
            else:
                reference = results["native"]["metrics"]
                if reference["scenario_sha256"] != metrics["scenario_sha256"]:
                    raise RuntimeError("Variants did not use the same test scenario")
                row["vs_native"] = compare(reference, metrics, eval_seed)
            results[name] = row
            print(cohort, arm, name, {k: metrics[k] for k in METRICS}, flush=True)
        rows[cohort] = results
        atomic(args.out / "results.json", rows)
    atomic(args.out / "status.json", dict(stage="complete"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "source", "decoder", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--eval-seed", type=int)
    p.add_argument("--eval-worlds", type=int)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS[:-1])
    p.add_argument("--particles", type=int, nargs="+", default=(16, 64),
                   help="Candidate counts to evaluate for sample_target.")
    args = p.parse_args()
    if args.variants[0] != "native" or len(set(args.variants)) != len(args.variants):
        p.error("Start with the native control and list each variant once")
    if args.eval_worlds is not None and args.eval_worlds < 2:
        p.error("Paired evaluation needs at least two worlds")
    if min(args.particles) < 2 or len(set(args.particles)) != len(args.particles):
        p.error("Candidate counts must be distinct and at least two")
    evaluate(args)
