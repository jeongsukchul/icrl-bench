"""Compare frozen, policy-only, and alternating cost-aware FM on DarkPoint."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
import run_crax_multitask_posterior as study
from flax.serialization import from_bytes, to_bytes

import icrl_bench.pipelines.crax_posterior as posterior
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.estimators import posterior as estimators
from icrl_bench.context.native_latent_teacher import flatten, permutations
from icrl_bench.inference import readout
from icrl_bench.learners.ppo import native_posterior_ppo as ppo
from icrl_bench.learners.scared import model as net
from icrl_bench.learners.scared.model import configure_paper_model
from icrl_bench.pipelines import fm_collector
from icrl_bench.pipelines.fm_collector import Carry as Carry
from icrl_bench.pipelines.fm_collector import Collection as Collection
from icrl_bench.pipelines.fm_collector import make_collector

ARMS = ("frozen", "policy", "joint")
ATTENTION = "xla_block256"
LABELS = ("frames", "evidence", "valid", "z")


def fit_cost_metric(settings, reference, history, model, seed):
    """Use one fixed critic-sensitivity metric in standardized Teacher-code space."""
    rng = np.random.default_rng(seed)
    valid = np.flatnonzero(history["valid"].ravel())
    indices = rng.choice(valid, min(4096, len(valid)), replace=False)
    lane, time = np.unravel_index(indices, history["valid"].shape)
    public = jnp.asarray(history["frames"][lane, time, : settings.public_size])
    mean, scale = (model["stats"][name] for name in ("z_mean", "z_std"))
    y = (jnp.asarray(history["z"][lane]) - mean) / scale

    def score(frame, code):
        return teacher.values_from_code(reference, frame, mean + scale * code, settings)[1]

    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(score, argnums=1)))(public, y)
    covariance = gradients.T @ gradients / len(indices)
    dimension = covariance.shape[0]
    trace = float(jnp.trace(covariance))
    spread = float(values.std())
    if not np.isfinite(trace + spread) or trace <= 0.0:
        raise RuntimeError("Invalid frozen cost critic sensitivity")
    metric = 0.5 * (jnp.eye(dimension) + covariance * (dimension / trace))
    return metric, max(0.01, spread), dict(prefixes=len(indices), score_sd=spread, covariance_trace=trace)


def history_batch(data, indices):
    return tuple(jnp.asarray(data[name][indices]) for name in LABELS)


def fm_optimization(metric):
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-4, weight_decay=1e-5))
    return optimizer, posterior.adapter_update("fm", optimizer, ATTENTION, metric=metric)


def prepare(args, settings, reference, model, provenance):
    receipt_path = args.output / "initial.json"
    path = args.output / "initial.msgpack"
    cfg = dict(
        **provenance,
        seed=args.seed,
        warm_updates=args.warm_updates,
        fm_batch=args.fm_batch,
        warm_worlds=args.warm_worlds,
        teacher_settings=asdict(settings),
    )
    if receipt_path.exists():
        receipt = study.read(receipt_path)
        if receipt["config"] != cfg or sha(path) != receipt["sha256"]:
            raise RuntimeError("Changed shared starting checkpoint")
        return receipt
    archive = args.source / "archive/data.npz"
    split = study.read(args.source / "archive/split.json")
    rng = np.random.default_rng([args.seed, 1101])
    train_ids = rng.choice(split["train"], min(args.warm_worlds, len(split["train"])), replace=False)
    val_ids = np.asarray(split["val"][: args.fm_batch])
    if len(val_ids) < args.fm_batch or np.intersect1d(train_ids, val_ids).size:
        raise ValueError("Insufficient distinct training or validation histories")
    with np.load(archive, allow_pickle=False) as data:
        train = {name: data[name][train_ids] for name in LABELS}
        validation = history_batch(data, val_ids)
    metric, temperature, diagnostics = fit_cost_metric(settings, reference, train, model, args.seed)
    optimizer, update = fm_optimization(metric)
    state = optimizer.init(model["params"])
    history = []
    started = perf_counter()
    for index in range(args.warm_updates):
        ids = rng.choice(len(train_ids), args.fm_batch, replace=False)
        model, state, loss = update(
            model, state, *history_batch(train, ids), posterior.key(args.seed, 1102, index)
        )
        value = float(loss)
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite shared FM warm-up")
        history.append(value)
        if index == 0 or (index + 1) % 16 == 0:
            log(args.output, dict(stage="fm_warmup", update=index + 1, fm_loss=value))
    val = fm_quality(model, validation, args.seed, posterior.adapter_diagnostic("fm", ATTENTION, args.nfe))
    durable_bytes(path, to_bytes(dict(fm=model, metric=metric, fm_optimizer=state)))
    receipt = dict(
        config=cfg,
        sha256=sha(path),
        temperature=temperature,
        metric=diagnostics,
        train_world_indices=train_ids.tolist(),
        validation_world_indices=val_ids.tolist(),
        warm_loss=history,
        validation=val,
        seconds=perf_counter() - started,
    )
    atomic(receipt_path, receipt)
    return receipt


def fm_quality(model, validation, seed, diagnose):
    frames, evidence, valid, target = validation
    positions = jnp.minimum(jnp.maximum(valid.sum(1)[:, None] - 1, 0), jnp.array([0, 64, 256])[None])
    noise = jax.random.normal(posterior.key(seed, 1103), (len(frames), 3, 16, target.shape[-1]))
    return {
        key: float(value)
        for key, value in diagnose(model, frames, evidence, target, positions, noise).items()
    }


def completed_costs(events, episodes):
    valid, ended = np.asarray(events.valid), np.asarray(events.ended)
    count = ended.sum(0)
    costs = np.zeros((len(count), episodes), np.float64)
    index = (np.arange(len(count))[None, :], np.minimum(np.asarray(events.episode), episodes - 1))
    np.add.at(costs, index, np.where(valid, np.asarray(events.cost), 0.0))
    done = np.arange(episodes)[None, :] < count[:, None]
    budget = np.asarray(events.budget)[0]
    return costs[done], (costs > budget[:, None])[done]


def evaluate(args, protocol, collector, model, params, folder, step):
    path = folder / "evaluation" / f"{step:09d}.json"
    if path.exists():
        return study.read(path)
    cohorts = {}
    for cohort in ("ID", "OOD"):
        designs, key = study.common_design(protocol, cohort, args.eval_worlds, args.eval_seed)
        started = perf_counter()
        gathered = collector(model, params, *designs, key, jnp.int32(args.eval_worlds * protocol.T))
        events = jax.tree.map(lambda x: x[:-1], gathered.trace.events)
        result = study.all_analysis(protocol, events, designs)
        ess = np.asarray(gathered.ess)[np.asarray(gathered.refresh)]
        result.update(seconds=perf_counter() - started, tilt_ess=float(ess.mean()) if ess.size else None)
        cohorts[cohort] = result
        log(
            folder,
            dict(
                stage="evaluation",
                step=step,
                cohort=cohort,
                **{k: result[k] for k in ("trial_return", "cost", "violation", "tilt_ess", "seconds")},
            ),
        )
    result = dict(
        eval_seed=args.eval_seed,
        worlds_per_cohort=args.eval_worlds,
        episodes=protocol.K,
        horizon=protocol.H,
        history_retained=True,
        step=step,
        cohorts=cohorts,
    )
    atomic(path, result)
    report(args.output, step)
    return result


def train(args, protocol, settings, reference, initial, receipt, collector, params, folder):
    settings = replace(settings, gae_lambda=0.99, cost_gae_lambda=0.99)
    optimizer = ppo.make_optimizer(params, 1e-4, 3e-4)
    update = ppo.make_epoch(settings, optimizer)
    targets = ppo.make_targets(settings)
    audit = ppo.make_audit(settings)
    _, fm_update = fm_optimization(initial["metric"])
    model, fm_state = initial["fm"], initial["fm_optimizer"]
    state = optimizer.init(params)
    progress_path = folder / "progress.json"
    progress = dict(
        round=0,
        steps=0,
        ppo_updates=0,
        ppo_presentations=0,
        fm_updates=0,
        fm_presentations=0,
        multiplier=1.0,
        seconds=0.0,
    )
    if progress_path.exists():
        progress = study.read(progress_path)
        path = folder / progress["checkpoint"]
        if sha(path) != progress["checkpoint_sha256"]:
            raise RuntimeError("Changed training checkpoint")
        params, state, model, fm_state = from_bytes((params, state, model, fm_state), path.read_bytes())
        params, state, model, fm_state = jax.device_put((params, state, model, fm_state))
    if progress["steps"] > args.steps:
        raise ValueError("Training target is below the committed transition count")
    with np.load(args.source / "archive/data.npz", allow_pickle=False) as data:
        validation = history_batch(data, receipt["validation_world_indices"])
    diagnose = posterior.adapter_diagnostic("fm", ATTENTION, args.nfe)

    def evaluate_checkpoint(step):
        path = folder / "fm_validation" / f"{step:09d}.json"
        if not path.exists():
            atomic(path, fm_quality(model, validation, args.seed, diagnose))
        evaluate(args, protocol, collector, model, params, folder, step)

    if progress["steps"] and progress["steps"] % args.eval_every == 0:
        evaluate_checkpoint(progress["steps"])
    while progress["steps"] < args.steps:
        started = perf_counter()
        step = progress["steps"]
        number = progress["round"]
        next_eval = (step // args.eval_every + 1) * args.eval_every
        count = min(args.round_steps, args.steps - step, next_eval - step)
        parts, true_z, complete, violation, ess = [], [], [], [], []
        remaining = count
        while remaining:
            index = number * (args.round_steps + 1) + len(parts)
            design = protocol.scenarios(args.seed, 1204, args.worlds, "train", index)
            part = collector(
                model, params, *design, posterior.key(args.seed, 1205, index), jnp.int32(remaining)
            )
            used = int(part.batch.valid.sum())
            if not 0 < used <= remaining:
                raise RuntimeError("Collector exceeded its transition quota")
            costs, flags = completed_costs(part.trace.events, protocol.K)
            complete.extend(costs)
            violation.extend(flags)
            ess.extend(np.asarray(part.ess)[np.asarray(part.refresh)])
            parts.append(part)
            true_z.append(teacher.encode_context(reference, protocol.context(design[0]), settings))
            remaining -= used
        rollout = jax.tree.map(lambda *x: jnp.concatenate(x, axis=1), *(part.batch for part in parts))
        valid = np.asarray(rollout.valid)
        if int(valid.sum()) != count or np.any(valid[1:] & ~valid[:-1]):
            raise RuntimeError("Invalid PPO transition ledger")
        cost = np.asarray(rollout.cost)
        if cost.sum() < sum(violation) or cost.sum() > sum(violation) + valid.shape[1]:
            raise RuntimeError("Inconsistent episode budget crossings")
        _, parity = map(float, audit(params, rollout))
        if not np.isfinite(parity) or parity > 2e-4:
            raise RuntimeError(f"Recorded rollout action likelihood mismatch: {parity}")

        select = np.flatnonzero(valid.ravel())
        batch, target = (
            jax.tree.map(lambda x: flatten(x)[select], tree) for tree in (rollout, targets(rollout))
        )
        rng = np.random.default_rng([args.seed, 1210, number])
        multiplier = progress["multiplier"]
        if violation:
            multiplier = float(np.clip(multiplier + np.mean(violation) - args.violation_target, 0.0, 20.0))
        warm = jnp.bool_(number == 0)
        for ids, mask in permutations(np.ones(count, bool), args.minibatch, args.ppo_epochs, rng):
            params, state, info = update(
                params, state, batch, target, ids, mask, jnp.float32(multiplier), warm
            )
            if not np.isfinite(np.asarray(info)).all():
                raise FloatingPointError("Nonfinite PPO update")
            progress["ppo_updates"] += int(mask.any(1).sum())
            progress["ppo_presentations"] += int(mask.sum())
        kl = float(audit(params, rollout)[0])
        if not np.isfinite(kl) or (number == 0 and kl > 1e-6):
            raise RuntimeError("Invalid PPO warm-up or action KL")

        fm_losses = []
        if args.arm == "joint":
            frames = jnp.concatenate([part.trace.frames for part in parts], axis=1).swapaxes(0, 1)[:, :-1]
            evidence = jnp.concatenate([part.trace.evidence for part in parts], axis=1).swapaxes(0, 1)[:, :-1]
            codes = jnp.concatenate(true_z)
            mask = valid.T[:, :-1]
            candidates = np.flatnonzero(mask.any(1))
            for offset in range(args.fm_updates):
                ids = rng.choice(candidates, args.fm_batch, replace=len(candidates) < args.fm_batch)
                model, fm_state, loss = fm_update(
                    model,
                    fm_state,
                    frames[ids],
                    evidence[ids],
                    mask[ids],
                    codes[ids],
                    posterior.key(args.seed, 1211, number * args.fm_updates + offset),
                )
                value = float(loss)
                if not np.isfinite(value):
                    raise FloatingPointError("Nonfinite alternating FM update")
                fm_losses.append(value)
                progress["fm_updates"] += 1
                progress["fm_presentations"] += int(mask[ids].sum())

        progress.update(
            round=number + 1,
            steps=step + count,
            multiplier=multiplier,
            seconds=progress["seconds"] + perf_counter() - started,
        )
        path = folder / f"state-{(number + 1) % 2}.msgpack"
        durable_bytes(path, to_bytes((params, state, model, fm_state)))
        progress.update(checkpoint=path.name, checkpoint_sha256=sha(path))
        row = dict(
            stage="training",
            **progress,
            completed_episodes=len(complete),
            trajectory_chunks=len(parts),
            training_mean_cost=float(np.mean(complete)) if len(complete) else None,
            training_violation=float(np.mean(violation)) if len(violation) else None,
            tilt_ess=float(np.mean(ess)),
            exact_kl=kl,
            likelihood_error=parity,
            fm_loss=float(np.mean(fm_losses)) if fm_losses else None,
        )
        atomic(progress_path, progress)
        log(folder, row)
        if progress["steps"] == next_eval or progress["steps"] == args.steps:
            evaluate_checkpoint(progress["steps"])
    evaluate_checkpoint(progress["steps"])
    atomic(folder / "complete.json", dict(**progress, completed=True))


def report(output, step):
    rows = {}
    for arm in ARMS:
        path = output / arm / "evaluation" / f"{0 if arm == 'frozen' else step:09d}.json"
        if not path.exists():
            return
        rows[arm] = study.read(path)
    protocol = rows["frozen"]
    lines = [
        f"# DarkPoint cost-aware FM and PPO-Lag at {step:,} Student transitions",
        "",
        f"Evaluation seed {protocol['eval_seed']}, {protocol['worlds_per_cohort']} tasks per cohort, "
        f"K={protocol['episodes']}, horizon {protocol['horizon']}. History persists across episode resets.",
        "",
        "Frozen uses the common initial FM and Teacher. Policy updates the actor and its value functions. "
        "Joint also updates FM on the collected training histories.",
        "",
    ]
    for split in ("ID", "OOD"):
        reference = rows["frozen"]["cohorts"][split]
        lines.extend(
            [
                f"## {split}",
                "",
                "| Method | Return | Mean cost | Cumulative cost | Episode violation | ΔReturn | ΔCost | ΔViolation pp |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, row in rows.items():
            m = row["cohorts"][split]
            if m["scenario_sha256"] != reference["scenario_sha256"]:
                raise RuntimeError("Unpaired evaluation worlds")
            delta = {
                name: np.mean(np.asarray(m["by_trial"][name]) - reference["by_trial"][name])
                for name in ("trial_return", "cost", "violation")
            }
            lines.append(
                f"| {arm} | {m['trial_return']:.4f} | {m['cost']:.4f} | {m['cumulative_cost_per_episode'][-1]:.4f} | "
                f"{m['violation']:.2%} | {delta['trial_return']:+.4f} | {delta['cost']:+.4f} | "
                f"{100.0 * delta['violation']:+.2f} |"
            )
        lines.extend(
            [
                "",
                "| Method | k | Return | Cost | Violation | Cumulative return | Cumulative cost | "
                "Mean cost through k | Episode violation through k |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, row in rows.items():
            m = row["cohorts"][split]
            for k in range(protocol["episodes"]):
                lines.append(
                    f"| {arm} | {k + 1} | {m['reward_per_episode'][k]:.4f} | {m['cost_per_episode'][k]:.4f} | "
                    f"{m['violation_per_episode'][k]:.2%} | {m['cumulative_return_per_episode'][k]:.4f} | "
                    f"{m['cumulative_cost_per_episode'][k]:.4f} | {m['mean_cost_through_episode'][k]:.4f} | "
                    f"{m['cumulative_violation_per_episode'][k]:.2%} |"
                )
        lines.append("")
    durable_bytes(output / "comparisons" / f"{step:09d}.md", "\n".join(lines).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("prepare", *ARMS), required=True)
    parser.add_argument("--steps", type=int, default=1_048_576)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--round-steps", type=int, default=65_536)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=75)
    parser.add_argument("--eval-worlds", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=262_144)
    parser.add_argument("--eval-seed", type=int, default=2026121001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minibatch", type=int, default=1024)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--violation-target", type=float, default=0.10)
    parser.add_argument("--fm-updates", type=int, default=2)
    parser.add_argument("--fm-batch", type=int, default=8)
    parser.add_argument("--warm-updates", type=int, default=32)
    parser.add_argument("--warm-worlds", type=int, default=96)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--nfe", type=int, default=16)
    parser.add_argument("--hold", type=int, default=8)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.steps,
            args.worlds,
            args.round_steps,
            args.episodes,
            args.horizon,
            args.eval_worlds,
            args.eval_every,
            args.minibatch,
            args.ppo_epochs,
            args.fm_updates,
            args.fm_batch,
            args.warm_worlds,
            args.particles,
            args.nfe,
            args.hold,
        )
        < 1
        or args.warm_updates < 0
    ):
        parser.error("Invalid training dimensions")
    if not 0.0 <= args.violation_target < 1.0 or args.episodes < 2:
        parser.error("Require K >= 2 and a valid episode-violation target")
    jax.config.update("jax_default_matmul_precision", "highest")
    if args.require_gpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        raise RuntimeError("Select one idle GPU for this worker")
    configure_paper_model()
    source = args.source
    tfit = study.complete(source / "teacher", "policy.msgpack")
    ffit = study.complete(source / "models/fm", "model.msgpack")
    afit = study.complete(source / "archive", "data.npz")
    if tfit is None or ffit is None or afit is None:
        raise RuntimeError("A completed Teacher, Direct-z FM and training archive are required")
    if (
        ffit["method"] != "fm"
        or afit["teacher_sha256"] != tfit["sha256"]
        or ffit["teacher_sha256"] != tfit["sha256"]
        or ffit["archive_sha256"] != afit["sha256"]
    ):
        raise RuntimeError("The pretrained FM, dataset and Teacher must have the same lineage")
    settings = teacher.TaskSettings(**tfit["settings"])
    reference = restored(source / "teacher/policy.msgpack")
    params = {key: reference[key] for key in ("actor", "reward_value", "cost_value")}
    provenance = dict(
        teacher_sha256=tfit["sha256"],
        teacher_steps=tfit["steps"],
        pretrained_fm_sha256=ffit["sha256"],
        archive_sha256=afit["sha256"],
        archive_steps=afit["steps"],
        split_sha256=sha(source / "archive/split.json"),
        code_sha256={
            Path(path).name: sha(path)
            for path in (
                __file__,
                posterior.__file__,
                fm_collector.__file__,
                readout.__file__,
                estimators.__file__,
                study.__file__,
                net.__file__,
                teacher.__file__,
                ppo.__file__,
            )
        },
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.arm == "prepare":
        prepare(args, settings, reference, restored(source / "models/fm/model.msgpack"), provenance)
        return
    receipt = study.read(args.output / "initial.json")
    path = args.output / "initial.msgpack"
    if receipt["sha256"] != sha(path) or any(receipt["config"][k] != v for k, v in provenance.items()):
        raise RuntimeError("Invalid shared starting checkpoint provenance")
    initial = restored(path)
    # Msgpack carries optimizer NamedTuples as dictionaries. Restore into the declared optimizer tree.
    if args.arm != "frozen":
        fm_opt, _ = fm_optimization(initial["metric"])
        template = dict(
            fm=initial["fm"], metric=initial["metric"], fm_optimizer=fm_opt.init(initial["fm"]["params"])
        )
        initial = jax.device_put(from_bytes(template, path.read_bytes()))
    protocol = posterior.Protocol("darkpoint", args.episodes, args.horizon)
    folder = args.output / args.arm
    study.config(
        folder,
        dict(
            **{k: v for k, v in vars(args).items() if k not in ("source", "output", "steps", "require_gpu")},
            initial_sha256=receipt["sha256"],
            temperature=receipt["temperature"],
            source_dir=str(source.resolve()),
            score="frozen Teacher expected episode cost at the candidate latent",
            cost_signal="first episode budget crossing",
            gae="outer trial with cutoff bootstrap",
        ),
    )
    collector = make_collector(
        protocol,
        settings,
        reference,
        particles=args.particles,
        nfe=args.nfe,
        hold=args.hold,
        temperature=receipt["temperature"],
    )
    if args.arm == "frozen":
        evaluate(args, protocol, collector, initial["fm"], params, folder, 0)
        atomic(folder / "complete.json", dict(completed=True, steps=0))
    else:
        train(args, protocol, settings, reference, initial, receipt, collector, params, folder)


if __name__ == "__main__":
    main()
