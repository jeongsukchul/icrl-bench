"""Train released SCARED with a JAX learner on CRAX or native HalfCheetah."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import crax_scared_tasks as release
import jax
import jax.numpy as jnp
import numpy as np
from crax_icrl_tasks import JAX_TASKS, make_task, metrics
from crax_scared_gymnasium import GymnasiumHalfCheetah, make_native_collector
from crax_scared_jax_rollout import dimensions, events, make_collector, reward_factor
from flax.serialization import from_bytes, to_bytes
from run_crax_velocity import metrics as velocity_metrics

from icrl_bench.learners.scared import learner
from icrl_bench.artifacts import atomic, durable_bytes, log, sha
from icrl_bench.pipelines.dark_learning import LATENT, WORLD
from icrl_bench.envs.scared import SCARED_GOAL_TASKS
from icrl_bench.learners.scared.model import ENCODERS
from icrl_bench.envs.crax.velocity_trial import PAPER_UNSEEN_ID, VELOCITY_TASK_SPLITS, encode_limit


def key(seed, stream, index=None):
    root = jax.random.fold_in(jax.random.PRNGKey(seed), stream)
    return root if index is None else jax.random.fold_in(root, index)


def velocity_context(seed):
    encoder = WORLD.init(key(seed, 79), jnp.zeros(1))
    return partial(encode_limit, encoder)


class Replay:
    def __init__(self, capacity, shape, episodes):
        self.rows = [None] * capacity
        self.valid_counts = np.zeros(capacity, dtype=np.int64)
        self.count = 0
        self.shape = shape
        self.episodes = episodes

    def extend(self, frames, budgets):
        if frames.shape[1:] != self.shape or len(frames) != len(budgets):
            raise ValueError("Replay trajectories do not match the training protocol")
        if not (np.count_nonzero(frames[:, 1:, -4], axis=1) == self.episodes).all():
            raise ValueError("Each replay trajectory must include every inner episode reset")
        counts = np.count_nonzero(frames[:, 1:, -2], axis=1)
        for frame, budget, valid in zip(frames, budgets, counts, strict=True):
            slot = self.count % len(self.rows)
            self.rows[slot] = frame, budget
            self.valid_counts[slot] = valid
            self.count += 1

    def sample(self, rng, count, *, with_transition_count=False):
        ids = np.asarray(jax.random.randint(rng, (count,), 0, min(self.count, len(self.rows))))
        frames, budgets = zip(*(self.rows[index] for index in ids), strict=True)
        result = (jax.device_put(np.stack(frames)), jax.device_put(np.asarray(budgets, dtype=np.float32)))
        if with_transition_count:
            return (*result, int(self.valid_counts[ids].sum()))
        return result


def save_replay(folder, name, frames, budgets, *, compress=False):
    path = folder / name
    pending = path.with_suffix(".pending")
    save = np.savez_compressed if compress else np.savez
    with pending.open("wb") as out:
        save(out, frames=frames, budgets=budgets)
        out.flush()
        os.fsync(out.fileno())
    pending.replace(path)


def read_checkpoint(folder, state, replay, *, encoder, context_size=0, context_seed=None):
    metadata = json.loads((folder / "checkpoint.json").read_text())
    if metadata.get("encoder", "transformer") != encoder:
        raise ValueError("The checkpoint has a different trajectory encoder")
    if (metadata.get("context_size", 0) != context_size
            or (context_size and metadata.get("context_seed") != context_seed)):
        raise ValueError("The checkpoint has a different privileged context encoding")
    state = jax.device_put(from_bytes(state, (folder / metadata["weights"]).read_bytes()))
    # Replay writes are chronological. Offset the ring when older chunks expired.
    chunks = metadata["chunks"]
    replay.count = metadata["trials"] - sum(item["count"] for item in chunks)
    for item in chunks:
        with np.load(folder / item["path"], allow_pickle=False) as chunk:
            replay.extend(chunk["frames"], chunk["budgets"])
    if replay.count != metadata["trials"]:
        raise RuntimeError("Replay chunks did not restore the checkpoint's trial count")
    return state, metadata


def import_replay(source, folder, metadata):
    imported = []
    for index, item in enumerate(metadata["chunks"]):
        original = source / item["path"]
        target = folder / f"imported-replay-{index:06d}.npz"
        if not (target.exists() and original.samefile(target)):
            try:
                os.link(original, target)
            except OSError:
                shutil.copyfile(original, target)
        imported.append({**item, "path": target.name})
    metadata["chunks"] = imported


def write_checkpoint(folder, state, progress, frames, budgets, rng, *, compress_replay=False):
    chunks = list(progress["chunks"])
    if frames is None:
        weights = f"learner-updates-{progress['updates']:06d}.msgpack"
    else:
        index = progress["rounds"]
        weights = f"learner-{index:06d}.msgpack"
        chunk = f"replay-{index:06d}.npz"
        save_replay(folder, chunk, frames, budgets, compress=compress_replay)
        chunks.append({"path": chunk, "count": len(budgets)})
    durable_bytes(folder / weights, to_bytes(state))
    previous_weights = progress["weights"]
    buffered = sum(item["count"] for item in chunks)
    expired = []
    while buffered - chunks[0]["count"] >= progress["replay_capacity"]:
        oldest = chunks.pop(0)
        buffered -= oldest["count"]
        expired.append(oldest["path"])
    progress.update(weights=weights, chunks=chunks, environment_rng=rng.bit_generator.state)
    atomic(folder / "checkpoint.json", progress)
    if previous_weights is not None and previous_weights != weights:
        (folder / previous_weights).unlink(missing_ok=True)
    for path in expired:
        (folder / path).unlink(missing_ok=True)


def collector_args(state, layouts, budgets, starts, rng, context_encoder=None):
    inputs = state["params"], state["spectral"], state["input_norm"], layouts, budgets, starts, rng
    return inputs if context_encoder is None else (*inputs, context_encoder(layouts))


def summarize(task, frames, budgets, *, keep_trials=False):
    observed = events(frames)
    if not hasattr(task, "base_limit"):
        result = metrics(task, observed, budgets, keep_trials=keep_trials)
        if getattr(task, "name", None) == "darkracecar" and task.episodes == 1:
            from icrl_bench.deployment import dark_racecar_io as io
            length = observed.valid.sum(1)
            last = frames[np.arange(len(frames)), length]
            position = last[:, 1:3] * io.ARENA_HALF_SIZE
            cos, sin = np.abs(last[:, 3]), np.abs(last[:, 4])
            extent = np.stack((cos * io.HALF_LENGTH + sin * io.HALF_WIDTH,
                               sin * io.HALF_LENGTH + cos * io.HALF_WIDTH), -1)
            boundary = (np.abs(position) + extent >= io.ARENA_HALF_SIZE - 1e-6).any(1)
            goals = observed.reward.sum(1) > 0
            result["boundary_failure_rate"] = float((boundary & ~goals).mean())
            result["numerical_failure_rate"] = float(((length < task.horizon) & ~goals & ~boundary).mean())
            result["mean_goal_steps"] = float(length[goals].mean()) if goals.any() else None
        return result
    value = velocity_metrics(task, observed, budgets, keep_trials=keep_trials)
    speed = observed.token[..., -2][observed.valid] * task.base_limit
    actions = frames[:, 1:, dimensions(task) - task.action_size:dimensions(task)][observed.valid]
    value.update(mean_abs_speed=float(np.abs(speed).mean()), max_forward_speed=float(speed.max()),
                 positive_cost_steps=int(np.count_nonzero(observed.cost[observed.valid] > 0)),
                 action_rms=float(np.sqrt(np.mean(actions ** 2))))
    if getattr(task, "name", None) == "ant":
        value["root_height_healthy_fraction"] = release.ant_root_height_fraction(
            task, frames[:, 1:, 1], observed.valid)
    return value


def evaluate(task, collector, state, settings, folder, progress, *, context_encoder=None, method="scared_sample"):
    totals = {}
    for channel, cohort in enumerate(release.evaluation_cohorts(task), start=101):
        if getattr(settings, "eval_cohorts", None) is not None and cohort not in settings.eval_cohorts:
            continue
        random = np.random.default_rng([settings.eval_seed, channel])
        scenarios = release.scenarios(task, random, settings.eval_worlds, cohort, key(settings.eval_seed, channel))
        layouts, budgets, starts = scenarios
        inputs = collector_args(state, layouts, budgets, starts, key(settings.eval_seed, channel + 1000), context_encoder)
        frames = np.asarray(collector(*inputs))
        value = summarize(task, frames, budgets, keep_trials=True)
        value["scenario_sha256"] = release.scenario_fingerprint(layouts, budgets, starts)
        value["budget_range"] = release.scenario_parameters(task, cohort)[1]
        value["trials"] = len(budgets)
        value["initial_budgets"] = budgets.tolist()
        value["training_steps"] = progress["steps"]
        value["optimizer_updates"] = progress["updates"]
        if not isinstance(task, GymnasiumHalfCheetah):
            value["initial_seed_fold"] = None if getattr(settings, "common_eval_starts", False) else 19
        if getattr(task, "velocity_task_split", None) == PAPER_UNSEEN_ID:
            value["velocity_multipliers"] = layouts[:, 0].tolist()
        totals[cohort] = {method: value}
        atomic(folder / f"{cohort.lower()}_results.json", totals[cohort])
        log(folder, dict(stage="evaluation", cohort=cohort, method=method, round=progress["rounds"],
                         steps=progress["steps"], updates=progress["updates"],
                         **{name: item for name, item in value.items() if name != "by_trial"}))
    return totals


def evaluation_due(args, progress):
    at_period = args.eval_every_rounds and progress["rounds"] % args.eval_every_rounds == 0
    at_first = args.eval_first_round and progress["rounds"] == 1
    return (at_period or at_first) and progress["steps"] < args.steps


def initialize(task, args, folder, *, context_size=0):
    shape = (task.episodes * task.horizon + 1, dimensions(task) + context_size + 7)
    replay = Replay(args.replay_trajectories, shape, task.episodes)
    state = learner.initial_state(key(args.seed, 0), dimensions(task), task.action_size,
                                  encoder=args.encoder, context_size=context_size)
    rng = np.random.default_rng(args.seed)
    progress = dict(
        weights=None, chunks=[], trials=0, rounds=0, steps=0, updates=0,
        start_round=0, initial_updates=0, initial_steps=0, positive_cost_steps=0,
        replay_capacity=args.replay_trajectories, task=args.task,
        episodes=task.episodes, horizon=task.horizon, physics=args.physics,
        release_velocity_boundary=args.release_velocity_boundary,
        root_displacement_velocity=args.root_displacement_velocity,
        disable_unhealthy_termination=args.disable_unhealthy_termination,
        velocity_task_split=args.velocity_task_split,
        context_size=context_size, context_seed=args.seed if context_size else None,
        car_command_limits=car_command_limits(args),
    )
    source = folder if args.resume else args.initialize
    if source is not None:
        state, progress = read_checkpoint(source, state, replay, encoder=args.encoder,
                                          context_size=context_size, context_seed=args.seed)
        for name, value in (("task", args.task), ("episodes", task.episodes), ("horizon", task.horizon)):
            if progress[name] != value:
                raise ValueError(f"The checkpoint has a different {name}")
        if (progress.get("physics", "crax") != args.physics
                or progress.get("release_velocity_boundary", False) != args.release_velocity_boundary
                or progress.get("root_displacement_velocity", False) != args.root_displacement_velocity
                or progress.get("disable_unhealthy_termination", False) != args.disable_unhealthy_termination
                or progress.get("velocity_task_split", "released") != args.velocity_task_split
                or progress.get("car_command_limits") != car_command_limits(args)):
            raise ValueError("The checkpoint uses a different environment or velocity task split")
        rng.bit_generator.state = progress["environment_rng"]
        if not args.resume:
            import_replay(source, folder, progress)
            progress["start_round"] += progress["rounds"]
            progress["initial_updates"] += progress["updates"]
            progress["initial_steps"] += progress["steps"]
            progress.update(weights=None, steps=0, updates=0, rounds=0,
                            positive_cost_steps=0, replay_capacity=args.replay_trajectories)
    progress["encoder"] = args.encoder
    return state, replay, rng, progress


def train(task, args, folder, *, context_encoder=None):
    point = not hasattr(task, "base_limit")
    context_size = 0 if context_encoder is None else LATENT
    method = "scared_sample" if context_encoder is None else "scared_teacher_oracle"
    settings = learner.Settings(task.action_size, task.episodes, reward_multiplier=10.0 if point else 1.0,
                                cost_multiplier=0.1 if point else 1.0,
                                unused_budget_fraction=1.0 if point else 10.0, reward_factor=reward_factor(task),
                                encoder=args.encoder, attention=args.attention,
                                skip_inactive_cost_scorer=args.skip_inactive_cost_scorer,
                                save_critic_matmuls=args.save_critic_matmuls, context_size=context_size,
                                paper_optimizer=getattr(args,"paper_model",False))
    state, replay, rng, progress = initialize(task, args, folder, context_size=context_size)
    native = isinstance(task, GymnasiumHalfCheetah)
    if native:
        collector = make_native_collector(task, reward_factor(task), encoder=args.encoder)
    else:
        collector = make_collector(task, encoder=args.encoder, release_velocity_boundary=args.release_velocity_boundary)
    evaluation_collector = collector
    if getattr(args, "common_eval_starts", False):
        evaluation_collector = make_collector(task, encoder=args.encoder,
                                              release_velocity_boundary=args.release_velocity_boundary,
                                              initial_seed_fold=None)
    update = learner.make_update(settings, args.microbatch_size,
                                 reuse_full_batch_embedding=args.learner_reuse_encoding)
    compiled_collectors = {}
    compiled_update = None
    timings = []
    nominal = args.train_worlds * task.episodes * task.horizon
    if progress["rounds"] == 0:
        fingerprint = hashlib.sha256(to_bytes(state["params"])).hexdigest()
        log(folder, dict(stage="initialized", policy_sha256=fingerprint, steps=0, updates=0))
    # A resume can begin just after a checkpoint and before that round's evaluation.
    if evaluation_due(args, progress):
        evaluate(task, evaluation_collector, state, args, folder, progress, context_encoder=context_encoder, method=method)

    while progress["steps"] < args.steps:
        index = progress["start_round"] + progress["rounds"]
        worlds = args.train_worlds
        if args.cap_final_round:
            remaining = args.steps - progress["steps"]
            worlds = min(worlds, max(1, remaining // (task.episodes * task.horizon)))
        layouts, budgets, seeds = release.scenarios(task, rng, worlds, "train", key(args.seed, 1000 + index))
        inputs = collector_args(state, layouts, budgets, seeds, key(args.seed, 1, index), context_encoder)
        if not native and worlds not in compiled_collectors:
            started = perf_counter()
            compiled_collectors[worlds] = collector.lower(*inputs).compile()
            log(folder, dict(stage="compiled_rollout", seconds=perf_counter() - started))
        started = perf_counter()
        roll = collector if native else compiled_collectors[worlds]
        frames = np.asarray(roll(*inputs))
        collection_seconds = perf_counter() - started
        stats = summarize(task, frames, budgets)
        replay.extend(frames, budgets)
        progress["trials"] = replay.count
        progress["steps"] += stats["active_steps"]
        positive_cost = int(np.count_nonzero(frames[:, 1:, -6] > 0))
        progress["positive_cost_steps"] += positive_cost
        wanted = release.target_updates(progress["steps"], nominal, args.updates_per_round)
        log(folder, dict(stage="collected", steps=progress["steps"], updates=progress["updates"],
                         collection_seconds=collection_seconds, pending_updates=wanted - progress["updates"],
                         positive_cost_steps=progress["positive_cost_steps"], **{
                             name: stats[name] for name in ("reward", "cost", "violation", "speed", "mean_abs_speed",
                                                           "max_forward_speed", "action_rms") if name in stats
                         }))

        update_times = []
        outputs = {}
        while progress["updates"] < wanted:
            step_index = progress["initial_updates"] + progress["updates"]
            started = perf_counter()
            sampled, ctg = replay.sample(key(args.seed, 2, step_index), args.batch_size)
            learner_key = key(args.seed, 3, step_index)
            if compiled_update is None:
                compile_start = perf_counter()
                compiled_update = update.lower(state, sampled, ctg, learner_key).compile()
                compilation = dict(stage="compiled_learner", seconds=perf_counter() - compile_start)
                if args.attention == "cudnn":
                    hlo = compiled_update.as_text()
                    compilation["cudnn_fused_forward"] = "__cudnn$fmhaSoftmax" in hlo
                    compilation["cudnn_fused_backward"] = "__cudnn$fmhaSoftmaxBackward" in hlo
                log(folder, compilation)
                started = perf_counter()
            state, values = compiled_update(state, sampled, ctg, learner_key)
            outputs = {name: float(value) for name, value in jax.device_get(values).items()}
            update_times.append(perf_counter() - started)
            progress["updates"] += 1
            log(folder, dict(stage="learning", updates=progress["updates"], steps=progress["steps"],
                             seconds=update_times[-1], **outputs))
        progress["rounds"] += 1
        row = dict(stage="training", round=progress["rounds"], steps=progress["steps"], updates=progress["updates"],
                   collection_seconds=collection_seconds, learner_seconds=sum(update_times),
                   update_seconds=update_times, **stats, **outputs)
        row["positive_cost_steps"] = progress["positive_cost_steps"]
        timings.append(row)
        log(folder, row)
        write_checkpoint(folder, state, progress, frames, budgets, rng, compress_replay=args.compress_replay)
        if evaluation_due(args, progress):
            evaluate(task, evaluation_collector, state, args, folder, progress, context_encoder=context_encoder, method=method)

    return state, progress, evaluation_collector, timings


def car_command_limits(args):
    speed = getattr(args, "car_command_speed_max", None)
    steering = getattr(args, "car_command_steer_max", None)
    return None if speed is None and steering is None else dict(speed_max=speed, steer_max=steering)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=JAX_TASKS)
    parser.add_argument("--physics", choices=("crax", "gymnasium"), default="crax")
    parser.add_argument("--velocity-task-split", choices=VELOCITY_TASK_SPLITS, default="released")
    parser.add_argument("--privileged-velocity-context", action="store_true",
                        help="Condition the actor and critics on the true velocity context after the trajectory encoder.")
    parser.add_argument("--release-velocity-boundary", action="store_true",
                        help="Return the terminal observation with the replenished budget at inner resets.")
    parser.add_argument("--root-displacement-velocity", action="store_true",
                        help="Compute the CRAX HalfCheetah reward and speed cost from integrated root displacement.")
    parser.add_argument("--disable-unhealthy-termination", action="store_true",
                        help="Use complete fixed-horizon episodes in CRAX locomotion with health checks.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--train-worlds", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--learner-reuse-encoding", action="store_true",
                        help="Share one history encoding across TD targets and online losses for a full logical batch.")
    parser.add_argument("--updates-per-round", type=int, default=16)
    parser.add_argument("--replay-trajectories", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261126)
    parser.add_argument("--eval-worlds", type=int, default=100)
    parser.add_argument("--eval-cohorts", nargs="+", choices=("ID", "OOD", "release_test", "example_budget"))
    parser.add_argument("--point-alpha", type=float, default=0.3)
    parser.add_argument("--cap-final-round", action="store_true")
    parser.add_argument("--eval-every-rounds", type=int, default=0, help="Periodic ID/OOD evaluation interval.")
    parser.add_argument("--eval-first-round", action="store_true", help="Evaluate after the first learner round.")
    parser.add_argument("--common-eval-starts", action="store_true",
                        help="Use the same initial-physics seeds as the JAX FM evaluation.")
    parser.add_argument("--compress-replay", action="store_true", help="Losslessly compress new replay chunks.")
    parser.add_argument("--encoder", choices=ENCODERS, default="transformer",
                        help="Trajectory encoder. MLP processes each timestep independently.")
    parser.add_argument("--attention", choices=("xla", "cudnn"), default="xla",
                        help="Transformer learner attention. cuDNN uses bfloat16 Q/K/V.")
    parser.add_argument("--skip-inactive-cost-scorer", action="store_true",
                        help="Skip the actor's cost scorer on microbatches with zero cost coefficients.")
    parser.add_argument("--save-critic-matmuls", action="store_true",
                        help="Save critic matrix products for backward instead of recomputing them.")
    parser.add_argument("--matmul-precision", choices=("high", "highest"), default="high")
    parser.add_argument("--wheel-speed", choices=("rear","mean"), default="rear")
    parser.add_argument("--car-command-speed-max", type=float)
    parser.add_argument("--car-command-steer-max", type=float)
    parser.add_argument("--paper-model", action="store_true", help="Use the 64-wide four-layer released Point Transformer.")
    parser.add_argument("--require-gpu", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--initialize", type=Path)
    initialization.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.paper_model:
        from crax_native_point import configure_paper_model
        configure_paper_model()
    point = args.task == "darkpoint"
    goal = point or args.task in SCARED_GOAL_TASKS
    spatial = goal or args.task in ("darkracecar", "darkant")
    native = args.physics == "gymnasium"
    limits = car_command_limits(args)
    if limits is not None and (args.task != "darkracecar" or any(x is None for x in limits.values())):
        parser.error("Specify both command limits for DarkRacecar only")
    if native and args.common_eval_starts:
        parser.error("Common-start evaluation requires JAX physics")
    if native and args.task != "halfcheetah":
        parser.error("Native Gymnasium physics is currently available for HalfCheetah")
    if args.root_displacement_velocity and (native or args.task != "halfcheetah"):
        parser.error("Root displacement velocity is available on CRAX HalfCheetah")
    if spatial and args.release_velocity_boundary:
        parser.error("Velocity reset handling is available for SafeVelocity tasks")
    if spatial and args.velocity_task_split == PAPER_UNSEEN_ID:
        parser.error("The unseen-ID velocity split requires SafeVelocity")
    if args.privileged_velocity_context and (spatial or native):
        parser.error("Privileged context training requires CRAX SafeVelocity")
    if args.disable_unhealthy_termination and (native or args.task not in ("ant", "hopper", "walker2d", "humanoid")):
        parser.error("Disabling unhealthy termination requires a CRAX locomotion environment with health checks")
    args.release_velocity_boundary = args.release_velocity_boundary or native
    args.episodes = args.episodes if args.episodes is not None else (20 if goal else 1 if spatial else 10)
    args.horizon = args.horizon if args.horizon is not None else (75 if goal else 300 if spatial else 200)
    sizes = (args.steps, args.episodes, args.horizon, args.train_worlds, args.batch_size,
             args.microbatch_size, args.updates_per_round, args.replay_trajectories, args.eval_worlds)
    if min(sizes) <= 0 or args.batch_size % args.microbatch_size:
        parser.error("Sizes must be positive and the batch must be divisible by the microbatch")
    if args.learner_reuse_encoding and args.microbatch_size != args.batch_size:
        parser.error("--learner-reuse-encoding requires one full logical batch")
    if args.eval_every_rounds < 0:
        parser.error("The periodic evaluation interval must be nonnegative")
    if args.point_alpha < 0 or not point and args.point_alpha != 0.3:
        parser.error("A nonnegative point alpha is available for DarkPoint only")
    if args.encoder == "mlp" and args.attention != "xla":
        parser.error("The MLP encoder does not use attention")
    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    if args.require_gpu and (jax.default_backend() != "gpu" or len(jax.local_devices()) != 1):
        parser.error("Exactly one JAX GPU must be visible")
    if args.attention == "cudnn" and jax.default_backend() != "gpu":
        parser.error("cuDNN attention requires a CUDA GPU")
    if "torch" in sys.modules:
        raise RuntimeError("The JAX entry point imported PyTorch")
    if native:
        task = GymnasiumHalfCheetah(args.episodes, args.horizon)
        task.velocity_task_split = args.velocity_task_split
    elif point:
        task = release.ReleasedDarkPoint(args.episodes, args.horizon, alpha=args.point_alpha)
    elif args.task=="darkracecar":
        from icrl_bench.envs.f1tenth.dark_racecar import DarkRacecar
        bounds = {} if limits is None else dict(command_speed_max=limits["speed_max"],
                                                command_steer_max=limits["steer_max"])
        task=DarkRacecar(args.episodes,args.horizon,wheel_speed=args.wheel_speed,**bounds)
    else:
        task = make_task(args.task, args.episodes, args.horizon, signed_budget=True,
                         root_displacement_velocity=args.root_displacement_velocity,
                         terminate_when_unhealthy=False if args.disable_unhealthy_termination else None,
                         velocity_task_split=args.velocity_task_split)
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=args.resume)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(jax_version=jax.__version__, device=jax.devices()[0].device_kind, learner="jax_optax",
                  rollout="gymnasium_cpu_jax_policy" if native else "jax_scan",
                  backend=task.backend if hasattr(task, "backend") else task.base.backend, torch_imported=False)
    if native:
        config["physics_versions"] = task.versions
    if args.velocity_task_split == PAPER_UNSEEN_ID:
        config["train_velocity_multipliers"] = list(release.scenario_parameters(task, "train")[0])
        config["id_velocity_multipliers"] = list(release.scenario_parameters(task, "ID")[0])
    if args.resume:
        previous = json.loads((folder / "config.json").read_text())
        previous.setdefault("learner_reuse_encoding", False)
        previous.setdefault("encoder", "transformer")
        previous.setdefault("paper_model", False)
        previous.setdefault("wheel_speed", "mean" if args.task=="darkracecar" else "rear")
        previous.setdefault("attention", "xla")
        previous.setdefault("physics", "crax")
        previous.setdefault("release_velocity_boundary", False)
        previous.setdefault("root_displacement_velocity", False)
        previous.setdefault("disable_unhealthy_termination", False)
        previous.setdefault("velocity_task_split", "released")
        previous.setdefault("privileged_velocity_context", False)
        previous.setdefault("point_alpha", 0.3)
        previous.setdefault("cap_final_round", False)
        previous.setdefault("car_command_speed_max", None)
        previous.setdefault("car_command_steer_max", None)
        ignored = ("steps", "resume", "initialize", "run_dir", "device", "jax_version", "require_gpu",
                   "eval_seed", "eval_worlds", "eval_cohorts", "eval_every_rounds", "eval_first_round", "compress_replay",
                   "skip_inactive_cost_scorer", "save_critic_matmuls", "common_eval_starts")
        if any(config[key] != previous.get(key) for key in config.keys() - set(ignored)):
            raise ValueError("Resume requires the training protocol recorded in config.json")
    atomic(folder / "config.json", config)
    started = perf_counter()
    context_encoder = velocity_context(args.seed) if args.privileged_velocity_context else None
    state, progress, collector, timings = train(task, args, folder, context_encoder=context_encoder)
    train_seconds = perf_counter() - started
    method = "scared_sample" if context_encoder is None else "scared_teacher_oracle"
    scores = evaluate(task, collector, state, args, folder, progress, context_encoder=context_encoder, method=method)
    if "torch" in sys.modules:
        raise RuntimeError("The JAX run loaded PyTorch")
    policy = folder / "policy.msgpack"
    durable_bytes(policy, to_bytes({name: state[name] for name in ("params", "input_norm", "spectral")}))
    result = dict(completed=True, config=config, training=progress, timings=timings,
                  train_seconds=train_seconds, elapsed_seconds=perf_counter() - started,
                  metrics=scores, policy_sha256=sha(policy))
    atomic(folder / "result.json", result)
    log(folder, dict(stage="complete", steps=progress["steps"], updates=progress["updates"]))


if __name__ == "__main__":
    main()
