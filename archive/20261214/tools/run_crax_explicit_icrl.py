"""Train and evaluate explicit history latents on the existing CRAX SCARED trials."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_bytes, msgpack_restore, to_bytes

import crax_icrl_tasks as tasks
import crax_scared_tasks as release
from crax_explicit_icrl_rollout import make_rollout
from run_crax_jax_scared import key, velocity_context
from run_crax_velocity import metrics as velocity_metrics
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.envs.crax.velocity_trial import PAPER_UNSEEN_ID, VelocityTrial, encode_limit


def load_teacher(folder, velocity, allow_intermediate):
    if not velocity:
        weights = folder / "teacher.msgpack"
        training = json.loads((folder / "teacher_training.json").read_text())
        steps = training["active_steps"] + training.get("guidance_active_steps", 0)
        model = restored(weights)
        return {name: model[name] for name in ("actor", "history")}, None, dict(
            source=str(weights), sha256=sha(weights), steps=steps, complete=True, kind="darkpoint_privileged",
            mode="point",
        )

    ppo_receipt = folder / "training.json"
    if ppo_receipt.is_file():
        training = json.loads(ppo_receipt.read_text())
        weights = folder / "policy.msgpack"
        digest = sha(weights)
        if (training["task"] != "halfcheetah" or training["hidden_limit"]
                or training["velocity_task_split"] != PAPER_UNSEEN_ID or not training["root_displacement_velocity"]
                or digest != training["policy_sha256"]):
            raise ValueError("The PPO-Lag Teacher must use the privileged CRAX HalfCheetah protocol")
        model = restored(weights)
        return {"actor": model["actor"]}, partial(encode_limit, model["history"]), dict(
            source=str(weights), sha256=digest, steps=training["active_steps"], complete=True,
            kind="ppo_lag_privileged", mode="ppo",
        )

    config = json.loads((folder / "config.json").read_text())
    if (config["task"] != "halfcheetah" or not config.get("privileged_velocity_context")
            or config["velocity_task_split"] != PAPER_UNSEEN_ID or not config["root_displacement_velocity"]
            or not config["release_velocity_boundary"] or config["encoder"] != "transformer"):
        raise ValueError("The Teacher must use the privileged CRAX HalfCheetah SCARED protocol")
    receipt = folder / "result.json"
    complete = receipt.is_file()
    if complete:
        result = json.loads(receipt.read_text())
        if not result["completed"]:
            raise ValueError("Teacher result must be completed")
        training = result["training"]
        weights = folder / "policy.msgpack"
        if sha(weights) != result["policy_sha256"]:
            raise ValueError("Teacher policy digest does not match the receipt")
    elif allow_intermediate:
        training = json.loads((folder / "checkpoint.json").read_text())
        weights = folder / training["weights"]
    else:
        raise ValueError("An intermediate Teacher requires --allow-intermediate-teacher")
    raw = msgpack_restore(weights.read_bytes())
    prefixes = ("tstep_encoder.", "traj_encoder.", "actor.")
    model = {"params": {name: value for name, value in raw["params"].items() if name.startswith(prefixes)},
             "spectral": raw["spectral"], "input_norm": raw["input_norm"]}
    return jax.device_put(model), velocity_context(config["seed"]), dict(
        source=str(weights), sha256=sha(weights), steps=training["steps"], complete=complete, kind="scared_privileged",
        mode="scared",
    )


def checked_collection(trial, episodes, cost_divisor=1):
    own, guide = trial.student, trial.teacher
    if not np.all(own.ended.sum(axis=1) == episodes):
        raise RuntimeError("Every collected Student trial must complete the requested episodes")
    if not (np.isfinite(trial.token[own.valid]).all() and np.isfinite(guide.action[guide.valid]).all()):
        raise RuntimeError("Nonfinite Student or Teacher transition")
    if np.any(own.cost[own.valid] > cost_divisor) or np.any(own.cost[own.valid] < 0):
        raise RuntimeError("Observed cost is outside the predictor's documented range")
    positions = np.arange(trial.block.shape[1])[None, :]
    if np.any(own.valid & ((trial.block < 0) | (trial.block > positions))):
        raise RuntimeError("A Teacher branch must start at or before its query")
    boundary = own.valid & (trial.block == positions)
    if not (np.all(guide.valid[boundary]) and not np.any(guide.valid & ~own.valid)
            and np.array_equal(own.observation[boundary], guide.observation[boundary])
            and np.array_equal(own.budget[boundary], guide.budget[boundary])
            and np.array_equal(own.episode[guide.valid], guide.episode[guide.valid])):
        raise RuntimeError("Teacher continuations must start from actual Student block boundaries")
    return {"student_steps": int(own.valid.sum()), "teacher_steps": int(guide.valid.sum()),
            "positive_cost_steps": int(np.sum(own.valid & (own.cost > 0))),
            "nonzero_reward_steps": int(np.sum(own.valid & (own.reward != 0)))}


def replay_blob(trial):
    return to_bytes(dict(student=trial.student._asdict(), teacher=trial.teacher._asdict(),
                         token=trial.token, block=trial.block))


def replay_trial(path):
    value = msgpack_restore(path.read_bytes())
    return icrl.Trial(icrl.Step(**value["student"]), icrl.Step(**value["teacher"]), value["token"], value["block"])


def describe(trial):
    valid = trial.student.valid
    token = trial.token[valid].astype(np.float64)
    rewards = trial.student.reward[valid]
    norm = {"mu": token.mean(axis=0).astype(np.float32), "nu": np.square(token).mean(axis=0).astype(np.float32)}
    return norm, np.float32(rewards.mean()), np.float32(max(float(rewards.std()), 0.01))


def collect_trials(task, collect, model, teacher, context, args, stream, worlds, episodes):
    rng = np.random.default_rng([args.seed, stream])
    sampler = release.scenarios if isinstance(task, (VelocityTrial, release.ReleasedDarkPoint)) else tasks.scenarios
    layouts, budgets, resets = sampler(task, rng, worlds, "train", key(args.seed, stream))
    labels = context(layouts) if context is not None else None
    return jax.device_get(collect(model, layouts, budgets, resets, key(args.seed, stream + 10000),
                                  np.int32(episodes), teacher, labels))


def training(args, task, student, teacher, context, policy_receipt):
    collect = make_rollout(task, args.block_steps, teacher_mode=policy_receipt["mode"])
    b2 = 0.99 if args.native_point else 0.999
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.learning_rate, b2=b2))
    opt = optimizer.init(student["params"])
    divisor = task.action_repeats if isinstance(task, release.ReleasedDarkPoint) else 1
    update = icrl.make_update(optimizer, args.reward_weight, args.cost_weight, divisor)
    folder = args.run_dir
    progress_path = folder / "training.json"
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {"rounds": []}
    history = [replay_trial(folder / row["replay"]) for row in progress["rounds"]]
    if history:
        student, opt = jax.device_put(from_bytes((student, opt), (folder / progress["state"]).read_bytes()))

    def save_warmstart():
        rows = progress["rounds"]
        student_steps = sum(row["student_steps"] for row in rows)
        suffix_steps = sum(row["teacher_steps"] for row in rows)
        if (args.warmstart_after is not None and student_steps + suffix_steps >= args.warmstart_after
                and not (folder / "warmstart.json").exists()):
            checkpoint = folder / "warmstart.msgpack"
            durable_bytes(checkpoint, to_bytes(student))
            atomic(folder / "warmstart.json", dict(policy_sha256=sha(checkpoint), teacher=policy_receipt,
                   round=len(rows), student_steps=student_steps, teacher_steps=suffix_steps))

    save_warmstart()
    steps = sum(row["student_steps"] + row["teacher_steps"] for row in progress["rounds"])
    index = len(history)
    while (index < len(args.curriculum) if args.train_transitions is None else steps < args.train_transitions):
        count = args.curriculum[min(index, len(args.curriculum) - 1)]
        worlds = args.train_worlds
        if args.train_transitions is not None:
            target = args.train_transitions
            if args.warmstart_after is not None and steps < args.warmstart_after:
                target = min(target, args.warmstart_after)
            worlds = min(worlds, max(1, (target - steps) // (2 * count * task.horizon)))
        started = perf_counter()
        trial = collect_trials(task, collect, student, teacher, context, args, 200 + index, worlds, count)
        collected = checked_collection(trial, count, divisor)
        steps += collected["student_steps"] + collected["teacher_steps"]
        collect_seconds = perf_counter() - started
        history.append(trial)
        replay = jax.tree.map(lambda *rows: np.concatenate(rows, axis=0), *history)
        norm, mean, std = describe(replay)
        student = dict(student, norm=jax.device_put(norm))
        max_steps = np.flatnonzero(replay.student.valid.any(axis=0))[-1] + 1
        length = min(replay.token.shape[1], 1 << (int(max_steps) - 1).bit_length())
        replay = jax.device_put(jax.tree.map(lambda x: x[:, :length], replay))
        sample = np.random.default_rng([args.seed, 300 + index])
        log(folder, dict(stage="collected", round=index + 1, episodes=count,
                         seconds=collect_seconds, **collected))
        fit_started = perf_counter()
        updates = args.updates
        if args.updates_per_100k is not None:
            previous_updates = sum(row["updates"] for row in progress["rounds"])
            updates = max(1, steps * args.updates_per_100k // 100_000 - previous_updates)
        for _ in range(updates):
            indices = sample.integers(0, replay.token.shape[0], args.batch_size)
            batch = jax.tree.map(lambda x: x[indices], replay)
            student, opt, summary = update(student, opt, batch, mean, std)
        summary = {name: float(value) for name, value in jax.device_get(summary).items()}
        if not all(np.isfinite(value) for value in summary.values()):
            raise RuntimeError("Nonfinite Student learner loss")
        row = dict(round=index + 1, episodes=count, updates=updates, **collected, collect_seconds=collect_seconds,
                   fit_seconds=perf_counter() - fit_started, train=summary, replay=f"data-{index + 1:03}.msgpack")
        state_name = f"learner-{index + 1:03}.msgpack"
        durable_bytes(folder / row["replay"], replay_blob(trial))
        durable_bytes(folder / state_name, to_bytes((student, opt)))
        previous = progress.get("state")
        progress = dict(rounds=[*progress["rounds"], row], state=state_name)
        atomic(progress_path, progress)
        if previous is not None:
            (folder / previous).unlink(missing_ok=True)
        log(folder, dict(stage="training", **row))
        save_warmstart()
        index += 1

    validation = collect_trials(task, collect, student, teacher, context, args, 500, args.validation_worlds,
                                task.episodes)
    validation_counts = checked_collection(validation, task.episodes, divisor)
    own_rewards = np.concatenate([row.student.reward[row.student.valid] for row in history])
    reward_mean, reward_std = np.float32(own_rewards.mean()), np.float32(max(float(own_rewards.std()), 0.01))
    evaluate_loss = jax.jit(partial(icrl.loss, reward_weight=args.reward_weight, cost_weight=args.cost_weight,
                                    cost_divisor=divisor))
    validation_metrics = []
    for start in range(0, args.validation_worlds, args.batch_size):
        batch = jax.tree.map(lambda x: x[start:start + args.batch_size], validation)
        _, numbers = evaluate_loss(student["params"], student["spectral"], student["norm"], batch, reward_mean, reward_std)
        stats = {name: float(value) for name, value in jax.device_get(numbers).items()}
        stats.update(student_steps=int(batch.student.valid.sum()), teacher_steps=int(batch.teacher.valid.sum()))
        validation_metrics.append(stats)
    totals = {name: sum(row[name] for row in progress["rounds"]) for name in ("student_steps", "teacher_steps")}
    receipt = dict(training=totals, validation=validation_counts, validation_batches=validation_metrics,
                   teacher=policy_receipt, reward_mean=float(reward_mean), reward_std=float(reward_std),
                   collected_steps=(policy_receipt["steps"] + sum(totals.values()) + validation_counts["student_steps"]
                                    + validation_counts["teacher_steps"]))
    durable_bytes(folder / "policy.msgpack", to_bytes(student))
    atomic(folder / "fit.json", receipt)
    log(folder, dict(stage="validation", **validation_counts))
    return student, receipt


def evaluate(args, task, student, baseline, *, collector=None):
    collect = make_rollout(task, args.block_steps) if collector is None else collector
    velocity = isinstance(task, VelocityTrial)
    settings = baseline["config"]
    worlds = args.eval_worlds or settings["eval_worlds"]
    scores = {}
    released_point = isinstance(task, release.ReleasedDarkPoint)
    native = hasattr(task, "evaluation_scenarios")
    cohorts = release.evaluation_cohorts(task) if released_point else ("ID", "OOD")
    for stream, cohort in enumerate(cohorts, 101):
        if getattr(args, "eval_cohorts", None) is not None and cohort not in args.eval_cohorts:
            continue
        rng = np.random.default_rng([settings["eval_seed"], stream])
        reset_key = key(settings["eval_seed"], stream)
        if native:
            designs = task.evaluation_scenarios(settings["eval_seed"], worlds, cohort)
        elif velocity or released_point:
            designs = release.scenarios(task, rng, worlds, cohort, reset_key)
        else:
            designs = tasks.scenarios(task, rng, worlds, cohort, reset_key, paired_budgets=True)
        layouts, budgets, resets = designs
        digest = release.scenario_fingerprint(layouts, budgets, resets)
        reference = baseline["metrics"].get(cohort, {}).get("scared_sample")
        if (reference is not None and worlds == settings["eval_worlds"] and reference.get("scenario_sha256", digest) != digest
                and args.episodes is None and args.horizon is None):
            raise RuntimeError("The SCARED and Student evaluation cohorts differ")
        rng = key(settings["eval_seed"], stream + 1000)
        batches = []
        realized_layouts = []
        for start in range(0, len(budgets), args.eval_batch):
            data = slice(start, start + args.eval_batch)
            trial = collect(student, layouts[data], budgets[data], resets[data], jax.random.fold_in(rng, start),
                            np.int32(task.episodes))
            batches.append(jax.device_get(trial.student))
            if native:
                realized_layouts.append(task.last_layouts)
        if native:
            digest = release.scenario_fingerprint(np.concatenate(realized_layouts), budgets, resets)
        steps = jax.tree.map(lambda *parts: np.concatenate(parts, axis=0), *batches)
        if velocity:
            events = SimpleNamespace(**steps._asdict(), token=np.stack((steps.speed, np.zeros_like(steps.speed)), axis=-1))
            result = velocity_metrics(task, events, budgets, keep_trials=True)
        else:
            result = tasks.metrics(task, steps, budgets, keep_trials=True)
        result.update(scenario_sha256=digest, trials=len(budgets), positive_cost_steps=int((steps.cost > 0).sum()),
                      initial_budgets=budgets.tolist())
        scores[cohort] = {getattr(args, "method", "explicit_icrl"): result}
        if reference is not None and worlds == settings["eval_worlds"] and args.episodes is None and args.horizon is None:
            scores[cohort]["scared"] = dict(reference, trial_return=reference.get("trial_return", task.episodes * reference["reward"]))
        atomic(args.run_dir / f"{cohort.lower()}_results.json", scores[cohort])
        log(args.run_dir, dict(stage="evaluation", cohort=cohort, **{k: v for k, v in result.items() if k != "by_trial"}))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="SCARED result.json")
    parser.add_argument("--teacher", type=Path, help="Frozen privileged Teacher run directory")
    parser.add_argument("--method", choices=("bc", "bc_ip", "explicit_icrl"), default="explicit_icrl")
    parser.add_argument("--native-point", action="store_true")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--latent-size", type=int, default=8)
    parser.add_argument("--block-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curriculum", type=int, nargs="+")
    parser.add_argument("--train-transitions", type=int)
    parser.add_argument("--warmstart-after", type=int)
    parser.add_argument("--train-worlds", type=int, default=20)
    parser.add_argument("--validation-worlds", type=int, default=10)
    parser.add_argument("--updates", type=int, default=128, help="Optimizer steps per curriculum round")
    parser.add_argument("--updates-per-100k", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--reward-weight", type=float, default=0.25)
    parser.add_argument("--cost-weight", type=float, default=0.25)
    parser.add_argument("--eval-batch", type=int, default=20)
    parser.add_argument("--allow-intermediate-teacher", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--eval-worlds", type=int, help="Override for reduced evaluation")
    parser.add_argument("--eval-cohorts", nargs="+", choices=("ID", "OOD", "release_test", "example_budget"))
    parser.add_argument("--episodes", type=int, help="Override for a smoke test")
    parser.add_argument("--horizon", type=int, help="Override for a smoke test")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    jax.config.update("jax_default_matmul_precision", "high")
    if args.require_gpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        parser.error("Exactly one JAX GPU must be visible")
    if args.native_point:
        from crax_native_point import NativeDarkPoint, configure_paper_model

        configure_paper_model()
        baseline = dict(completed=True, config=dict(task="darkpoint", profile="paper", episodes=20, horizon=75,
                         eval_worlds=100, eval_seed=20261126), metrics={}, training={"steps": None})
    else:
        if args.baseline is None or args.teacher is None:
            parser.error("A SCARED baseline and Teacher checkpoint are required")
        baseline = json.loads(args.baseline.read_text())
    config = baseline["config"]
    name = config["task"]
    if not baseline["completed"] or name not in ("halfcheetah", "darkpoint"):
        parser.error("Use a completed HalfCheetah SafeVelocity or DarkPoint SCARED baseline")
    velocity = name == "halfcheetah"
    if (velocity and (config["velocity_task_split"] != PAPER_UNSEEN_ID or not config["root_displacement_velocity"])
            or not velocity and config.get("profile") != "paper"):
        parser.error("The baseline must use the existing paper_unseen_id or paired DarkPoint protocol")
    episodes, horizon = args.episodes or config["episodes"], args.horizon or config["horizon"]
    if args.curriculum is None:
        args.curriculum = [count for count in (1, 2, 4, 8) if count < episodes] + [episodes] * 3
    sizes = (args.latent_size, args.block_steps, args.train_worlds, args.validation_worlds, args.updates,
             args.batch_size, args.eval_batch, episodes, horizon, *args.curriculum)
    if (min(sizes) < 1 or max(args.curriculum) > episodes or args.learning_rate <= 0
            or min(args.reward_weight, args.cost_weight) < 0 or args.eval_worlds is not None and args.eval_worlds <= 0):
        parser.error("Invalid history, training, or evaluation sizes")
    if any(value is not None and value < 1 for value in (args.train_transitions, args.warmstart_after, args.updates_per_100k)):
        parser.error("Optional budgets and training rates must be positive")
    if args.native_point:
        task = NativeDarkPoint(episodes, horizon)
        teacher, context = None, None
        receipt = dict(steps=0, complete=True, kind="privileged_waypoint_planner", mode="point_planner")
    else:
        task = tasks.make_task(name, episodes, horizon, signed_budget=True, root_displacement_velocity=velocity,
                               velocity_task_split=PAPER_UNSEEN_ID if velocity else "released")
        teacher, context, receipt = load_teacher(args.teacher, velocity, args.allow_intermediate_teacher)
    observation_size = task.base.observation_size if velocity else task.observation_size
    width = 0 if args.method == "bc" else args.latent_size
    student = icrl.initial_model(key(args.seed, 100), observation_size, task.action_size, width)
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(task=name, teacher_receipt=receipt, baseline_sha256=sha(args.baseline) if args.baseline else None,
                    device=jax.devices()[0].device_kind, trained_latent_size=width)
    settings_path = folder / "config.json"
    devices = []
    if settings_path.is_file():
        previous = json.loads(settings_path.read_text())
        devices = previous.pop("devices_used", [previous["device"]])
        if dict(previous, device=settings["device"]) != settings:
            raise ValueError("Existing run settings, Teacher or SCARED reference differ")
    settings["devices_used"] = list(dict.fromkeys([*devices, settings["device"]]))
    atomic(settings_path, settings)
    if (folder / "result.json").is_file():
        print((folder / "result.json").read_text(), flush=True)
        return
    started = perf_counter()
    log(folder, dict(stage="starting", device=settings["device"], teacher_steps=receipt["steps"], task=name,
                     latent_size=args.latent_size, curriculum=args.curriculum))
    fit_path = folder / "fit.json"
    if fit_path.is_file():
        student, fit = restored(folder / "policy.msgpack"), json.loads(fit_path.read_text())
    else:
        student, fit = training(args, task, student, teacher, context, receipt)
    scores = evaluate(args, task, student, baseline)
    atomic(folder / "result.json", dict(completed=True, config=settings, trained=fit, metrics=scores,
                                        baseline_steps=baseline["training"]["steps"], seconds=perf_counter() - started))
    log(folder, dict(stage="complete", collected_steps=fit["collected_steps"]))


if __name__ == "__main__":
    main()
