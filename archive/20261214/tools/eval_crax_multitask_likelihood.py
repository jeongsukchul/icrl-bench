"""Evaluate likelihood-based context inference with archived CRAX policies."""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as posterior
import eval_crax_likelihood_context as velocity
import fit_crax_cost_likelihood as speed_likelihood
import run_crax_multitask_posterior as study
from crax_native_point import configure_paper_model
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.inference.evidence.likelihood_context import discrete_quantile, update_discrete_cost_belief
from icrl_bench.envs.crax.velocity_trial import PAPER_TRAIN_LIMITS


TASKS = ("ant", "hopper", "walker2d", "humanoid", "darkpoint")
VELOCITY_MODES = ("raw", "projected_risk", "analytic_risk", "corrected_risk", "learned_likelihood",
                  "scalar_likelihood", "oracle", "oracle_risk")
LEARNED = len(velocity.MODES)
SCALAR = LEARNED + 1
NFE = 16
FIT_SAMPLES = 200_000


def archive_observations(folder, protocol, seed, receipt):
    """Recover completed observations from the next valid causal frame."""
    path = folder / "archive/data.npz"
    if sha(path) != receipt["sha256"]:
        raise ValueError(f"Changed shared training archive {path}")
    split = study.read(folder / "archive/split.json")
    first_feedback = protocol.public_size + 1
    data = {}
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["frames"]
        valid = archive["valid"]
        layouts = archive["layout"]
        for key in ("train", "val"):
            worlds = np.asarray(split[key], dtype=np.int64)
            trial_idx, step = np.nonzero(valid[worlds, :-1] & valid[worlds, 1:])
            if key == "train" and len(step) > FIT_SAMPLES:
                sample = np.random.default_rng([seed, 226]).choice(len(step), FIT_SAMPLES, replace=False)
                trial_idx, step = trial_idx[sample], step[sample]
            trial = worlds[trial_idx]
            cost = frames[trial, step + 1, first_feedback + 1]
            row = dict(layout=layouts[trial], cost=cost, worlds=len(worlds))
            if protocol.velocity:
                row["speed"] = frames[trial, step + 1, first_feedback + 3]
            else:
                row["reward"] = frames[trial, step + 1, first_feedback]
                row["previous_xy"] = 1.5 * frames[trial, step, 12:14]
                row["completed_xy"] = 1.5 * frames[trial, step + 1, first_feedback + 3:first_feedback + 5]
            if not len(step) or not np.isfinite(cost).all():
                raise ValueError(f"Invalid training archive split {key}")
            data[key] = row
    return data


def fit_velocity(data, params, settings):
    limits = np.asarray(PAPER_TRAIN_LIMITS, dtype=np.float32)
    ztable = np.asarray(teacher.encode_context(params, jnp.asarray(limits[:, None]) - 1., settings))
    mean, std = ztable.mean(0), np.maximum(ztable.std(0), .05)
    audits = {}
    for name, row in data.items():
        multiplier = row["layout"][:, 0]
        if not np.isin(multiplier, limits).all() or not np.isin(row["cost"], [0., 1.]).all():
            raise ValueError("Expected training-grid multiplier and binary observed speed costs")
        mismatch = ((row["speed"] > multiplier) != (row["cost"] > 0.))
        if np.any(mismatch & (np.abs(row["speed"] - multiplier) > 1e-6)):
            raise ValueError("Archived feedback does not match completed CRAX speed")
        audits[name] = dict(tasks=row["worlds"], transitions=len(multiplier),
                            positive_fraction=float(row["cost"].mean()), roundoff_mismatches=int(mismatch.sum()))
    train = data["train"]
    if not 0 < train["cost"].mean() < 1:
        raise ValueError("Speed likelihood needs both observed cost labels")
    fit = speed_likelihood.fit(train["speed"], train["layout"][:, 0], train["cost"],
                               ztable, limits, mean, std)
    val = data["val"]
    validation = speed_likelihood.validation(fit, val["speed"], val["layout"][:, 0], val["cost"], ztable, limits)
    scalar = limits[:, None]
    scalar_fit = speed_likelihood.fit(train["speed"], train["layout"][:, 0], train["cost"], scalar, limits,
                                      scalar.mean(0), scalar.std(0))
    scalar_validation = speed_likelihood.validation(scalar_fit, val["speed"], val["layout"][:, 0], val["cost"],
                                                     scalar, limits)
    grid = (jnp.arange(1024, dtype=jnp.float32) + .5) / 1024
    grid_code = teacher.encode_context(params, grid[:, None] - 1., settings)
    threshold = np.asarray(grid_code @ jnp.asarray(fit["w"], jnp.float32) + np.float32(fit["b"]))
    audit = dict(threshold_inversions=int((np.diff(threshold) < 0).sum()),
                 low_prior_mae=float(np.abs(threshold[:512] - np.asarray(grid[:512])).mean()),
                 threshold_min=float(threshold.min()), threshold_max=float(threshold.max()))
    return dict(model=fit, validation=validation, scalar_model=scalar_fit, scalar_validation=scalar_validation,
                archive=audits, threshold_audit=audit)


def velocity_collector(protocol, settings):
    selector = velocity.make_selector(settings, nfe=NFE)
    grid = (jnp.arange(1024, dtype=jnp.float32) + .5) / 1024

    @jax.jit
    def collect(model, params, layouts, budgets, seeds, rng, probe, weight, bias, temperature,
                scalar_weight, scalar_bias, scalar_temperature, mode):
        n = len(budgets)
        home, state = protocol.start(layouts, budgets, seeds)
        feedback = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        cache = net.init_cache(n, protocol.T)
        logp = jnp.full((n, len(grid)), -jnp.log(jnp.float32(len(grid))), jnp.float32)
        grid_code = teacher.encode_context(params, grid[:, None] - 1., settings)
        use_scalar = mode == SCALAR
        threshold = jnp.where(use_scalar, grid * scalar_weight + scalar_bias, grid_code @ weight + bias)
        temperature = jnp.where(use_scalar, scalar_temperature, temperature)
        actual = layouts[:, 0]
        use_learned = (mode == LEARNED) | use_scalar
        use_flow = (mode == velocity.RAW) | (mode == velocity.PROJECTED_RISK) | (mode == velocity.CORRECTED_RISK)
        flow_rng = jax.random.fold_in(rng, 53)
        action_rng = jax.random.fold_in(rng, 54)

        def step(carry, t):
            state, feedback, evidence, cache, logp = carry
            frame = protocol.frame(state, budgets, feedback)
            features = protocol.evidence_features(evidence)
            hidden, cache = jax.lax.cond(
                use_flow,
                lambda: net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                            model["stats"]["norm"], frame, cache, t),
                lambda: (jnp.zeros((n, net.WIDTH), frame.dtype), cache),
            )

            def fit_choice():
                estimate = jnp.exp(logp) @ grid
                lower = discrete_quantile(grid, logp, velocity.RISK_Q)
                decision = jnp.clip(lower - velocity.MARGIN, velocity.PRIOR_LOW, velocity.PRIOR_HIGH)
                return teacher.encode_context(params, decision[:, None] - 1., settings), (
                    estimate, decision, jnp.zeros_like(estimate))

            def other_choice():
                code, diagnostic = selector(model, params, probe[:-1, 0], probe[-1, 0], hidden, features,
                                            jax.random.fold_in(flow_rng, t), mode, actual)
                return code, (diagnostic["estimate"], diagnostic["decision"], diagnostic["importance_ess"])

            code, (estimate, decision, ess) = jax.lax.cond(use_learned, fit_choice, other_choice)
            public = frame[..., :protocol.public_size]
            mean, log_std = teacher.action_from_code(params, public, code, settings)
            noise = jax.random.normal(jax.random.fold_in(action_rng, t), mean.shape)
            action = jnp.tanh(mean + jnp.exp(log_std) * noise)
            following, event = protocol.step(state, home, layouts, budgets, action)

            def update():
                updated = update_discrete_cost_belief(logp, protocol.sensor(event)[:, 0],
                                                      event.cost, threshold, temperature)
                return jnp.where(event.valid[:, None], updated, logp)

            logp = jax.lax.cond(use_learned, update, lambda: logp)
            interval = velocity.feasible_interval(features, velocity.PRIOR_LOW, velocity.PRIOR_HIGH)
            diagnostics = dict(estimate_error=jnp.abs(estimate - actual), decision_exceeds_actual=decision > actual,
                               importance_ess_fraction=ess, interval_width=interval.high - interval.low,
                               both_bounds=(features[:, 4] > 0.) & (features[:, 5] > 0.))
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event), cache, logp), (
                event, diagnostics)

        return jax.lax.scan(step, (state, feedback, evidence, cache, logp), jnp.arange(protocol.T))[1]

    return collect


def summarize_trace(diagnostics, events, protocol):
    index = np.asarray(events.episode)
    valid = np.asarray(events.valid)
    output = {}
    for name, array in diagnostics.items():
        values = np.asarray(array)
        output[name] = dict(mean=float(values[valid].mean()),
                            per_episode=[float(values[valid & (index == k)].mean()) for k in range(protocol.K)])
    return output


def fit_or_load(output, folder, protocol, params, settings, seed, archive_fit, fit_fn):
    path = output / "likelihood.json"
    if path.is_file():
        record = study.read(path)
        if record["archive_sha256"] != archive_fit["sha256"] or record["teacher_sha256"] != archive_fit["teacher_sha256"]:
            raise ValueError("Likelihood provenance changed")
        return record
    start = perf_counter()
    data = archive_observations(folder, protocol, seed, archive_fit)
    record = fit_fn(data, params, settings)
    record.update(archive_sha256=archive_fit["sha256"], teacher_sha256=archive_fit["teacher_sha256"],
                  seconds=perf_counter() - start)
    atomic(path, record)
    return record


def verify_budget(args, folder, protocol, teacher_fit, archive_fit, flow_fit, scared_fit):
    if args.minimum_interactions is None:
        return {}
    actual_fm = teacher_fit["steps"] + archive_fit["steps"]
    actual_scared = scared_fit["steps"]
    fm_presentations = teacher_fit["sampled_transitions"] + flow_fit["sampled_transitions"]
    scared_presentations = scared_fit["sampled_transitions"]
    full_batch = 32 * protocol.T
    cap = args.comparison_samples
    if min(actual_fm, actual_scared) < args.minimum_interactions:
        raise ValueError(f"Below the evaluation interaction minimum: FM {actual_fm}, SCARED {actual_scared}")
    if teacher_fit["validation_steps"] != 0 or teacher_fit["selected_steps"] != teacher_fit["steps"]:
        raise ValueError("Expected final fixed-budget Teacher checkpoint")
    if fm_presentations != cap or not 0 <= cap - scared_presentations < full_batch:
        raise ValueError(f"Unexpected optimizer exposure: FM {fm_presentations}, SCARED {scared_presentations}")
    if protocol.velocity and (actual_fm != actual_scared or scared_presentations != cap):
        raise ValueError("Fixed-length evaluation requires identical training budgets")
    receipt = study.read(folder / "adapters_complete.json")
    if not receipt["completed"] or receipt["steps"] != actual_fm or receipt["sampled_transitions"] != fm_presentations:
        raise ValueError("Finished FM pipeline receipt disagrees with training stages")
    return dict(minimum_interactions=args.minimum_interactions, comparison_samples=cap,
                fm_interactions=actual_fm, scared_interactions=actual_scared,
                fm_presentations=fm_presentations, scared_presentations=scared_presentations)


def run_seed(args, seed, protocol, settings, scared_rollout, collector, shared, modes, fit_fn):
    folder = args.source / args.task / f"seed_{seed}"
    output = args.output / args.task / f"seed_{seed}"
    params, task_settings, teacher_fit = study.load_teacher(args, folder)
    if task_settings != settings:
        raise ValueError("Archived Teacher settings differ across training seeds")
    flow_fit = study.complete(folder / "models/fm", "model.msgpack")
    scared_fit = study.complete(folder / "scared_b32", "policy.msgpack")
    archive_fit = study.read(folder / "archive/fit.json")
    if not flow_fit or not scared_fit or flow_fit["teacher_sha256"] != teacher_fit["sha256"]:
        raise ValueError(f"Missing or incompatible completed models {folder}")
    if flow_fit["archive_sha256"] != archive_fit["sha256"] or archive_fit["teacher_sha256"] != teacher_fit["sha256"]:
        raise ValueError(f"Training archive provenance mismatch {folder}")
    budget = verify_budget(args, folder, protocol, teacher_fit, archive_fit, flow_fit, scared_fit)
    config = dict(task=args.task, training_seed=seed, evaluation_seed=args.eval_seed,
                  worlds=args.worlds, K=protocol.K, H=protocol.H, modes=list(modes), nfe=NFE,
                  history_carried=True, source=str(folder), teacher=teacher_fit,
                  fm=flow_fit, scared=scared_fit, archive=archive_fit, prior_seed=args.prior_seed,
                  point_particles=args.point_particles, prior=[0., 1.] if protocol.velocity else None,
                  risk_quantile=velocity.RISK_Q if protocol.velocity else None,
                  risk_margin=velocity.MARGIN if protocol.velocity else None,
                  runtime={package: version(package) for package in ("jax", "brax", "mujoco", "mujoco-mjx")})
    if budget:
        config["training_budget"] = budget
    study.config(output, config)
    status_path = output / "status.json"
    if status_path.is_file() and study.read(status_path).get("stage") == "complete":
        return
    model = restored(folder / "models/fm/model.msgpack")
    scared = restored(folder / "scared_b32/policy.msgpack")
    probe = jnp.asarray(study.read(folder / "archive/probe.json")["probe"], jnp.float32)
    atomic(status_path, dict(stage="fitting"))
    fitted = fit_or_load(output, folder, protocol, params, settings, seed, archive_fit, fit_fn)
    if protocol.velocity:
        weights = fitted["model"]
        scalar = fitted["scalar_model"]
        arguments = (probe, jnp.asarray(weights["w"], jnp.float32), np.float32(weights["b"]),
                     np.float32(weights["temperature"]), np.float32(scalar["w"][0]), np.float32(scalar["b"]),
                     np.float32(scalar["temperature"]))
    else:
        probe_receipt = study.read(folder / "archive/probe.json")
        arguments = (shared, jnp.asarray(fitted["model"]["coefficients"], jnp.float32),
                     probe, np.float32(probe_receipt["tau"]))
    result_path = output / "results.json"
    results = study.read(result_path) if result_path.exists() else {}
    for name in modes:
        rows = results.setdefault(name, {})
        for cohort in ("ID", "OOD"):
            design, rng = study.common_design(protocol, cohort, args.worlds, args.eval_seed)
            fingerprint = study.scenario_fingerprint(*design)
            if cohort in rows:
                if rows[cohort]["metrics"]["scenario_sha256"] != fingerprint:
                    raise ValueError(f"Scenario changed for {name}/{cohort}")
                continue
            atomic(status_path, dict(stage="evaluating", method=name, cohort=cohort))
            print(args.task, seed, name, cohort, "start", flush=True)
            start = perf_counter()
            if name == "scared":
                _, events = scared_rollout(scared["params"], scared["spectral"], scared["input_norm"], *design, rng)
                diagnostics = {}
            else:
                if protocol.velocity:
                    index = {"learned_likelihood": LEARNED, "scalar_likelihood": SCALAR}.get(name)
                    if index is None:
                        index = velocity.MODES.index(name)
                else:
                    index = modes.index(name) - 1
                events, diagnostics = collector(model, params, *design, rng, *arguments, jnp.int32(index))
            jax.block_until_ready(events)
            metrics = study.all_analysis(protocol, events, design)
            if protocol.velocity:
                speed = np.asarray(protocol.sensor(events))[..., 0]
                valid = np.asarray(events.valid)
                min_speed = np.where(valid, speed, np.inf).min(axis=0)
                metrics["by_trial"]["min_normalized_speed"] = min_speed.tolist()
            elif name == "prior_layout":
                from crax_point_likelihood import layout_support

                metrics["layout_support"] = layout_support(shared, design[0])
            rows[cohort] = dict(metrics=metrics, diagnostics=summarize_trace(diagnostics, events, protocol),
                                seconds=perf_counter() - start)
            atomic(result_path, results)
            print(args.task, seed, name, cohort,
                  {key: metrics[key] for key in ("trial_return", "cost", "violation")},
                  f"{rows[cohort]['seconds']:.2f}s", flush=True)
    atomic(status_path, dict(stage="complete", evaluations=sum(len(rows) for rows in results.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=2026120801)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--point-particles", type=int, default=1024)
    parser.add_argument("--prior-seed", type=int, default=2026120802)
    parser.add_argument("--minimum-interactions", type=int)
    parser.add_argument("--comparison-samples", type=int)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if (args.minimum_interactions is None) != (args.comparison_samples is None):
        parser.error("Supply both training budget requirements")
    if args.minimum_interactions is not None and min(args.minimum_interactions, args.comparison_samples) < 1:
        parser.error("Training budget requirements must be positive")
    if not args.cpu_smoke and (jax.default_backend() != "gpu" or jax.local_device_count() != 1):
        raise RuntimeError("Expected exactly one visible GPU")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    protocol = posterior.Protocol(args.task, 20, 75) if args.task == "darkpoint" else posterior.Protocol(args.task, 10, 200)
    receipt_dir = args.source / args.task / f"seed_{args.training_seeds[0]}" / "teacher"
    settings = teacher.TaskSettings(**study.read(receipt_dir / "fit.json")["settings"])
    scared_rollout = posterior.scared_collector(protocol)
    if protocol.velocity:
        modes = ("scared", *VELOCITY_MODES)
        collector, shared, fit_fn = velocity_collector(protocol, settings), None, fit_velocity
    else:
        from crax_point_likelihood import MODES, collector_for, fit_point, neutral_layouts

        modes = ("scared", *MODES)
        collector = collector_for(protocol, settings, nfe=NFE)
        shared = neutral_layouts(args.prior_seed, args.point_particles)
        fit_fn = fit_point
    for seed in args.training_seeds:
        run_seed(args, seed, protocol, settings, scared_rollout, collector, shared, modes, fit_fn)


if __name__ == "__main__":
    main()
