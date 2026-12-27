"""Train DarkPoint SCARED, optionally conditioned on cost-tilted FM context."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import run_crax_fm_policy as fm
import run_crax_multitask_posterior as study
from flax.serialization import from_bytes, to_bytes

import icrl_bench.pipelines.crax_posterior as posterior
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import device, learner
from icrl_bench.learners.scared import model as net
from icrl_bench.learners.scared.model import configure_paper_model
from icrl_bench.pipelines import device_replay

BATCH = 32
MICROBATCH = 8


def actor(params, history, code):
    return net.actor_distribution(params, "actor", jnp.concatenate((history, code), -1), primary=True)


def rollout_policy(state):
    return {key: state[key] for key in ("params", "spectral", "input_norm")}


def initialize(protocol, settings, model, multiplier, seed, *, head_width=None, input_size=None):
    """Insert zero latent columns while preserving the released policy and Q outputs."""
    original = model["params"]
    params = dict(original)
    latent = settings.code_size
    name = "actor.base.in_layer.weight"
    params[name] = jnp.pad(params[name], ((0, 0), (0, latent)))
    for prefix in ("critics", "cost_critics"):
        name = f"{prefix}.net.inp_layer.weight"
        weights = params[name]
        pad = jnp.zeros((weights.shape[0], latent, weights.shape[2]), weights.dtype)
        params[name] = jnp.concatenate((weights[:, : net.WIDTH], pad, weights[:, net.WIDTH :]), axis=1)
    size = input_size or (protocol.frame_size + protocol.evidence_size)
    state = learner.initial_state(posterior.key(seed, 2100), size, protocol.action,
                                  context_size=latent, head_width=head_width)
    if state["params"].keys() != params.keys() or any(
        state["params"][key].shape != value.shape for key, value in params.items()
    ):
        raise ValueError("Archived SCARED model dimensions do not match the current protocol")
    hidden = jax.random.normal(posterior.key(seed, 2101), (2, 4, net.WIDTH))
    z = jax.random.normal(posterior.key(seed, 2102), (2, 4, latent))
    augmented = jnp.concatenate((hidden, z), -1)
    actions = jnp.zeros((2, 4, len(net.GAMMAS), protocol.action))
    for before, after in zip(
        net.actor_distribution(original, "actor", hidden, primary=True), actor(params, hidden, z), strict=True
    ):
        np.testing.assert_allclose(before, after, atol=2e-5, rtol=2e-5)
    for prefix in ("critics", "cost_critics"):
        before = net.critic(original, prefix, hidden, actions)
        after = net.critic(params, prefix, augmented, actions)
        np.testing.assert_allclose(before, after, atol=2e-5, rtol=2e-5)
    lagrange = jnp.float32(multiplier)
    return dict(
        state,
        **rollout_policy(dict(model, params=params)),
        targets=net.copy_prefixes(params, learner.PREDICTORS, net.TARGET_PREFIXES),
        scorers=net.copy_prefixes(params, learner.PREDICTORS[:2], net.SCORER_PREFIXES),
        optimizer=learner.ADAM.init(params),
        lagrange=lagrange,
        dual_optimizer=learner.ADAM.init(lagrange),
    )


def replay_rows(protocol, result, layouts, budgets, settings, teacher_params=None, *, use_evidence=True):
    """Keep the executed latent and the next decision that supplies the replay TD target."""
    events = result.trace.events
    valid = np.asarray(events.valid[:-1]).T
    keep = valid.any(1)
    valid = valid[keep]
    frames = np.asarray(result.trace.frames).swapaxes(0, 1)[keep]
    evidence = np.asarray(result.trace.evidence).swapaxes(0, 1)[keep]
    features = (np.asarray(posterior.scared_frame(frames, evidence, protocol.action))
                if use_evidence else frames).copy()
    state_valid = np.pad(valid, ((0, 0), (1, 0))) | np.pad(valid, ((0, 0), (0, 1)))
    features[~state_valid] = net.PAD
    executed = np.asarray(events.action[:-1]).swapaxes(0, 1)[keep]
    features[:, 1:, -protocol.action :] = np.where(valid[..., None], executed, net.PAD)
    next_context = np.asarray(result.batch.context).swapaxes(0, 1)[keep]
    rows = dict(
        features=features,
        reward=np.asarray(events.reward[:-1]).T[keep],
        cost=np.asarray(events.cost[:-1]).T[keep],
        reset=np.asarray(events.ended[:-1]).T[keep],
        terminal=np.asarray(events.trial_done[:-1]).T[keep] & valid,
        valid=valid,
        budget=np.asarray(budgets)[keep],
        context=next_context,
    )
    if teacher_params is not None:
        labels = teacher.encode_context(teacher_params, protocol.context(layouts), settings)
        rows.update(frames=frames[:, :-1], evidence=evidence[:, :-1], z=np.asarray(labels)[keep])
    return rows


def read_chunk(path, fields):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k] for k in fields}


def replay_pool(parts, fields, capacity):
    if not parts:
        return None
    keep = slice(-capacity, None) if capacity else slice(None)
    return {k: np.concatenate([part[k] for part in parts], axis=0)[keep] for k in fields}


def train(
    args, protocol, teacher_settings, teacher_params, settings, initial, state, collector, folder, prep_steps,
    *, batch_size=BATCH, microbatch=MICROBATCH, prune_replay=False, training_collector=None,
):
    model = initial["fm"] if initial else None
    fm_state = initial["fm_optimizer"] if initial else None
    joint = args.arm == "joint"
    fm_update = fm.fm_optimization(initial["metric"])[1] if joint else None
    replay_fields = learner.Batch._fields
    archive_fields = (*replay_fields, "frames", "evidence", "z") if joint else replay_fields
    eval_offset = prep_steps if args.total_steps is not None else 0
    progress_path = folder / "progress.json"
    progress = dict(
        round=0,
        steps=0,
        updates=0,
        sampled_transitions=0,
        fm_updates=0,
        fm_presentations=0,
        chunks=[],
        seconds=0.0,
    )
    if progress_path.exists():
        progress = study.read(progress_path)
        checkpoint = folder / progress["checkpoint"]
        if sha(checkpoint) != progress["checkpoint_sha256"]:
            raise RuntimeError("Changed SCARED learner checkpoint")
        state, model, fm_state = jax.device_put(from_bytes((state, model, fm_state), checkpoint.read_bytes()))
    else:
        log(
            folder,
            dict(
                stage="initialized",
                steps=0,
                updates=0,
                context_size=settings.context_size,
                lambda_value=float(state["lagrange"]),
                target=args.steps,
            ),
        )
    if args.steps < progress["steps"]:
        raise ValueError("Target is below the committed rollout count")
    if int(state["optimizer"].count) != progress["updates"]:
        raise RuntimeError("SCARED optimizer ledger differs from saved step count")
    replay, saved_trials = [], 0
    for name in reversed(progress["chunks"]):
        chunk = read_chunk(folder / name, replay_fields)
        replay.append(chunk)
        saved_trials += len(chunk["valid"])
        if args.replay_trials and saved_trials >= args.replay_trials:
            break
    execution = device.options(args, batch_size, microbatch)
    engine = device.DeviceLearner(args, settings, microbatch) if execution else None
    use_evidence = not getattr(args, "no_event_summary", False)
    if engine:
        for part in reversed(replay):
            engine.replay.append(part)
    else:
        pool = replay_pool(replay[::-1], replay_fields, args.replay_trials)
    del replay

    @jax.jit
    def update(state, batch, key):
        return learner.learner_step(state, batch, key, settings, microbatch=microbatch)

    def evaluate_checkpoint():
        fm.evaluate(args, protocol, collector, model, rollout_policy(state), folder, progress["steps"])

    if progress["steps"] and (progress["steps"] + eval_offset) % args.eval_every == 0:
        evaluate_checkpoint()
    while progress["steps"] < args.steps:
        started = perf_counter()
        number, step = progress["round"], progress["steps"]
        remaining = min(
            args.round_steps, args.steps - step, args.eval_every - (step + eval_offset) % args.eval_every
        )
        quota = remaining
        parts, names = [], []
        with device_replay.Writes(study.save_npz, getattr(args, "async_replay", False)) as writes:
            while remaining:
                name = f"replay/{number:04d}-{len(parts):02d}.npz"
                path = folder / name
                counts = None
                if path.exists():
                    part = read_chunk(path, archive_fields)
                else:
                    index = number * (args.round_steps + 1) + len(parts)
                    design = protocol.scenarios(args.seed, 2200, args.worlds, "train", index)
                    result = (training_collector or collector)(
                        model,
                        rollout_policy(state),
                        *design,
                        posterior.key(args.seed, 2201, index),
                        jnp.int32(remaining),
                    )
                    if engine and not joint:
                        part, counts = device_replay.replay_rows(result, design[1], protocol.action, use_evidence)
                    else:
                        part = replay_rows(
                            protocol, result, design[0], design[1], teacher_settings,
                            teacher_params if joint else None, use_evidence=use_evidence,
                        )
                    writes.submit(path, part)
                if counts is None:
                    if (part["valid"][:, 1:] & ~part["valid"][:, :-1]).any():
                        raise RuntimeError("Replay padding must be a suffix")
                    counts = part["valid"].sum(1)
                count = int(counts.sum())
                if not 0 < count <= remaining:
                    raise RuntimeError("Replay transition quota mismatch")
                if engine:
                    engine.replay.append(part, counts)
                parts.append(part)
                names.append(name)
                remaining -= count

            rng = np.random.default_rng([args.seed, 2202, number])
            presentations = (step + quota) * args.utd
            updates = progress["updates"] + args.updates_per_round
            collection_seconds = perf_counter()-started
            if engine:
                state, diagnostics = engine.train(
                    state, rng, progress, batch_size, presentations if args.utd else updates, bool(args.utd)
                )
            else:
                pool = replay_pool(parts if pool is None else [pool, *parts], replay_fields, args.replay_trials)
                diagnostics = {}
                while progress["sampled_transitions"] < presentations if args.utd else progress["updates"] < updates:
                    indices = rng.integers(0, len(pool["valid"]), size=batch_size)
                    values = {k: jnp.asarray(pool[k][indices]) for k in replay_fields}
                    if not settings.context_size:
                        values["context"] = None
                    batch = learner.Batch(**values)
                    key = posterior.key(args.seed, 2203, progress["updates"])
                    state, info = update(state, batch, key)
                    diagnostics = {k: float(v) for k, v in info.items()}
                    if not np.isfinite(list(diagnostics.values())).all():
                        raise FloatingPointError("Nonfinite SCARED learner update")
                    progress["updates"] += 1
                    progress["sampled_transitions"] += int(diagnostics["valid_transitions"])
            before_join = perf_counter()
        diagnostics.update(collection_seconds=collection_seconds, replay_wait_seconds=perf_counter()-before_join)
        if int(state["optimizer"].count) != progress["updates"]:
            raise RuntimeError("Unexpected SCARED update count")

        fm_losses = []
        if joint:
            fresh = {k: np.concatenate([part[k] for part in parts]) for k in fm.LABELS}
            for _ in range(args.fm_updates):
                ids = rng.choice(
                    len(fresh["valid"]), args.fm_batch, replace=len(fresh["valid"]) < args.fm_batch
                )
                model, fm_state, loss = fm_update(
                    model,
                    fm_state,
                    *fm.history_batch(fresh, ids),
                    posterior.key(args.seed, 2204, progress["fm_updates"]),
                )
                fm_losses.append(float(loss))
                progress["fm_updates"] += 1
                progress["fm_presentations"] += int(fresh["valid"][ids].sum())
            if not np.isfinite(fm_losses).all():
                raise FloatingPointError("Nonfinite alternating FM update")
        chunks = progress["chunks"] + names
        expired = []
        if prune_replay and args.replay_trials:
            sizes = progress.get("chunk_sizes", []) + [len(part["valid"]) for part in parts]
            if len(sizes) != len(chunks):
                raise RuntimeError("Replay chunk ledger is incomplete")
            kept = 0
            first = len(chunks)
            while first and kept < args.replay_trials:
                first -= 1
                kept += sizes[first]
            expired, chunks = chunks[:first], chunks[first:]
            progress["chunk_sizes"] = sizes[first:]
        progress.update(
            round=number + 1,
            steps=step + quota,
            chunks=chunks,
            seconds=progress["seconds"] + perf_counter() - started,
        )
        path = folder / f"state-{(number + 1) % 2}.msgpack"
        durable_bytes(path, to_bytes((state, model, fm_state)))
        progress.update(checkpoint=path.name, checkpoint_sha256=sha(path))
        atomic(progress_path, progress)
        for name in expired:
            (folder / name).unlink(missing_ok=True)
        log(
            folder,
            dict(
                stage="training",
                **{k: v for k, v in progress.items() if k not in ("chunks", "chunk_sizes")},
                total_interactions=prep_steps + progress["steps"],
                utd=progress["sampled_transitions"] / progress["steps"],
                fm_loss=float(np.mean(fm_losses)) if fm_losses else None,
                **diagnostics,
            ),
        )
        if (progress["steps"] + eval_offset) % args.eval_every == 0 or progress["steps"] == args.steps:
            evaluate_checkpoint()
    evaluate_checkpoint()
    atomic(folder / "complete.json", dict(completed=True, **progress))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, help="Teacher and training archive for latent-conditioned arms")
    cli.add_argument("--scared", type=Path, help="Opt in to the archived SCARED continuation experiment")
    cli.add_argument("--initial", type=Path, help="Prepared cost-aware FM for latent-conditioned arms")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--arm", choices=("scared", *fm.ARMS), required=True)
    cli.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Cost tilt strength. Zero selects FM candidates uniformly.",
    )
    cli.add_argument("--seed", type=int, default=42)
    data_budget = cli.add_mutually_exclusive_group()
    data_budget.add_argument("--steps", type=int, default=1_048_576, help="New Student training transitions")
    data_budget.add_argument(
        "--total-steps", type=int, help="Training transitions including Teacher and FM archive"
    )
    cli.add_argument("--worlds", type=int, default=64)
    cli.add_argument("--round-steps", type=int, default=65_536)
    replay_budget = cli.add_mutually_exclusive_group()
    replay_budget.add_argument("--updates-per-round", type=int, default=64)
    replay_budget.add_argument(
        "--utd", type=int, default=0, help="Target valid replay presentations per Student transition"
    )
    cli.add_argument(
        "--replay-trials", type=int, default=0, help="Limit replay to the most recent trial histories"
    )
    cli.add_argument("--fm-updates", type=int, default=2)
    cli.add_argument("--fm-batch", type=int, default=8)
    cli.add_argument("--eval-worlds", type=int, default=32)
    cli.add_argument("--eval-every", type=int, default=262_144)
    cli.add_argument("--eval-seed", type=int, default=2026121001)
    device.arguments(cli)
    cli.add_argument("--no-event-summary", action="store_true",
                     help="Omit the extra eight public evidence features on the SCARED baseline")
    args = cli.parse_args()
    if not np.isfinite(args.strength) or args.strength < 0:
        cli.error("Tilt strength must be finite and nonnegative")
    vanilla = args.arm == "scared"
    if args.no_event_summary and not vanilla:
        cli.error("Use the paired runner to ablate event summaries for posterior arms")
    if vanilla and any((args.source, args.scared, args.initial)):
        cli.error("The vanilla SCARED arm uses random initialization and zero explicit context dimensions")
    if not vanilla and (args.source is None or args.initial is None):
        cli.error("FM arms require --source and --initial")
    if args.arm == "frozen" and args.scared is None:
        cli.error("The archived frozen arm requires --scared")
    if min(args.utd, args.replay_trials) < 0:
        cli.error("UTD and replay capacity must be nonnegative")
    if (
        min(
            args.steps,
            args.worlds,
            args.round_steps,
            args.updates_per_round,
            args.fm_updates,
            args.fm_batch,
            args.eval_worlds,
            args.eval_every,
        )
        < 1
    ):
        cli.error("Experiment dimensions must be positive")
    if jax.default_backend() != "gpu" or len(jax.local_devices()) != 1:
        raise RuntimeError("Select a single available GPU")
    jax.config.update("jax_default_matmul_precision", "highest")
    configure_paper_model()
    protocol = posterior.Protocol("darkpoint", 20, 75)
    reference, initial, receipt = None, None, None
    teacher_steps, archive_steps = 0, 0
    temperature = None
    if vanilla:
        teacher_settings = protocol.settings(context_mode="blind")
    else:
        tfit = study.complete(args.source / "teacher", "policy.msgpack")
        afit = study.complete(args.source / "archive", "data.npz")
        receipt = study.read(args.initial / "initial.json")
        path = args.initial / "initial.msgpack"
        if (
            not tfit
            or not afit
            or sha(path) != receipt["sha256"]
            or tfit["sha256"] != receipt["config"]["teacher_sha256"]
            or afit["sha256"] != receipt["config"]["archive_sha256"]
        ):
            raise RuntimeError("Invalid shared Teacher/FM lineage")
        teacher_steps = tfit["steps"] + tfit.get("validation_steps", 0)
        archive_steps = afit["steps"]
        reference = restored(args.source / "teacher/policy.msgpack")
        teacher_settings = teacher.TaskSettings(**tfit["settings"])
        base = restored(path)
        optimizer, _ = fm.fm_optimization(base["metric"])
        template = dict(
            fm=base["fm"], metric=base["metric"], fm_optimizer=optimizer.init(base["fm"]["params"])
        )
        initial = jax.device_put(from_bytes(template, path.read_bytes()))
        if args.strength:
            temperature = receipt["temperature"] / args.strength
    prep_steps = teacher_steps + archive_steps
    if args.total_steps is not None:
        args.steps = args.total_steps - prep_steps
        if args.steps <= 0:
            cli.error("The pipeline transition budget must include Student learning")

    cfg = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in {"steps", "total_steps", "utd", "replay_trials", "execution", "async_replay", "pack", "no_event_summary", "preserve_microbatch_rng"}
    }
    cfg.update(device.options(args, BATCH, MICROBATCH))
    if args.no_event_summary:
        cfg["no_event_summary"] = True
    if args.scared is None:
        settings = learner.Settings(
            protocol.action,
            protocol.K,
            reward_multiplier=10.0,
            cost_multiplier=0.1,
            unused_budget_fraction=1.0,
            attention=fm.ATTENTION,
            context_size=teacher_settings.code_size,
            paper_optimizer=True,
            skip_inactive_cost_scorer=True,
            save_critic_matmuls=True,
        )
        state = learner.initial_state(
            posterior.key(args.seed, 2100),
            protocol.frame_size + (0 if args.no_event_summary else protocol.evidence_size),
            protocol.action,
            context_size=settings.context_size,
        )
        cfg.update(
            learner_initialization="random",
            initial_state_sha256=sha256(to_bytes(state)).hexdigest(),
            initial_lambda=float(state["lagrange"]),
            initial_optimizer_updates=int(state["optimizer"].count),
            teacher_transitions=teacher_steps,
            archive_transitions=archive_steps,
            teacher_sha256=tfit["sha256"] if not vanilla else None,
            archive_sha256=afit["sha256"] if not vanilla else None,
            target_student_transitions=args.steps,
            target_total_transitions=prep_steps + args.steps,
            target_utd=args.utd,
            replay_trials=args.replay_trials,
        )
    else:
        sfit = study.complete(args.scared, "policy.msgpack")
        old_policy = restored(args.scared / "policy.msgpack")
        log_path = args.scared / "metrics.jsonl"
        entries = (json.loads(line) for line in reversed(log_path.read_text().splitlines()) if line.strip())
        multiplier = next(row["lambda_value"] for row in entries if "lambda_value" in row)
        state = initialize(protocol, teacher_settings, old_policy, multiplier, args.seed)
        scared_recipe = study.read(args.scared / "config.json")
        settings = replace(
            learner.Settings(**scared_recipe["settings"]),
            context_size=teacher_settings.code_size,
            attention=fm.ATTENTION,
        )
        cfg.update(
            scared_policy_sha256=sfit["sha256"],
            scared_pretrained_steps=sfit["steps"],
            scared_pretrained_updates=sfit["updates"],
            initial_lambda=multiplier,
            optimizer_reset=True,
        )
    collector = fm.make_collector(
        protocol,
        teacher_settings,
        reference,
        particles=16,
        nfe=16,
        hold=8,
        temperature=temperature,
        student_actor=actor,
        use_evidence=not args.no_event_summary,
    )
    folder = args.output / args.arm
    study.config(
        folder,
        dict(
            **cfg,
            learner_settings=asdict(settings),
            initial_temperature=receipt["temperature"] if receipt else None,
            temperature=temperature,
            initial_sha256=receipt["sha256"] if receipt else None,
            batch=BATCH,
            microbatch=MICROBATCH,
            replay="new trials" if vanilla else "new trials with recorded candidate latent",
        ),
    )
    (folder / "replay").mkdir(exist_ok=True)
    if args.arm == "frozen":
        fm.evaluate(args, protocol, collector, initial["fm"], rollout_policy(state), folder, 0)
        atomic(folder / "complete.json", dict(completed=True, steps=0))
    else:
        train(
            args,
            protocol,
            teacher_settings,
            reference,
            settings,
            initial,
            state,
            collector,
            folder,
            prep_steps,
            prune_replay=bool(args.execution != "reference"),
        )


if __name__ == "__main__":
    main()
