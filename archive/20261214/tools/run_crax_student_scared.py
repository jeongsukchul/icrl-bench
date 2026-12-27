"""Continue BC+IP with SCARED updates on the Student's own interaction data."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, msgpack_restore, to_bytes

import crax_icrl_tasks as tasks
import crax_scared_tasks as release
from crax_explicit_icrl_rollout import make_rollout
from crax_scared_jax_rollout import reward_factor
from run_crax_explicit_icrl import evaluate
from run_crax_jax_scared import key
from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha


ACTOR_LAYERS = ("in_layer", "layers.0", "out_layer")


def initial_actor(model):
    source = model["params"]["actor"]["params"]
    weights = {}
    for i, name in enumerate(ACTOR_LAYERS):
        layer = source[f"Dense_{i}"]
        repeats = len(net.GAMMAS) if name == "out_layer" else 1
        weights[f"actor.base.{name}.weight"] = jnp.tile(layer["kernel"].T, (repeats, 1))
        weights[f"actor.base.{name}.bias"] = jnp.tile(layer["bias"], repeats)
    return weights


def deployed(model, state, action_size):
    actor = {}
    for i, name in enumerate(ACTOR_LAYERS):
        weight = state["params"][f"actor.base.{name}.weight"]
        bias = state["params"][f"actor.base.{name}.bias"]
        if name == "out_layer":
            weight, bias = weight[-2 * action_size:], bias[-2 * action_size:]
        actor[f"Dense_{i}"] = {"kernel": weight.T, "bias": bias}
    return dict(model, params=dict(model["params"], actor={"params": actor}))


def frozen_hash(model):
    frozen = {"encoder": model["params"]["encoder"], "latent": model["params"]["latent"],
              "spectral": model["spectral"], "norm": model["norm"]}
    return hashlib.sha256(to_bytes(frozen)).hexdigest()


def student_replay(trial, budgets, episodes):
    if trial.teacher is not None or trial.latent is None:
        raise ValueError("SCARED replay requires Student-only transitions and frozen latents")
    own = trial.student
    if not np.all(own.ended.sum(axis=1) == episodes):
        raise ValueError("Calculate the violation mask on complete Student trials")
    inputs = np.concatenate((own.observation, own.budget[..., None], trial.latent), axis=-1)
    context = np.pad(inputs, ((0, 0), (0, 1), (0, 0)))
    actions = np.pad(own.action, ((0, 0), (1, 0), (0, 0)))
    terminal = own.ended & (own.episode == episodes - 1)
    return learner.Batch(actions, own.reward, own.cost, own.ended, terminal, own.valid, budgets, context)


def train(args, task, model, warm):
    folder = args.run_dir
    action_size = task.action_size
    width = model["params"]["actor"]["params"]["Dense_0"]["kernel"].shape[0]
    state = learner.initial_state(key(args.seed, 611), action_size, action_size, head_input_size=width,
                                  initial_actor=initial_actor(model))
    point = isinstance(task, release.ReleasedDarkPoint)
    settings = learner.Settings(action_size, task.episodes, reward_multiplier=10.0 if point else 1.0,
                                cost_multiplier=0.1 if point else 1.0, unused_budget_fraction=1.0 if point else 10.0,
                                reward_factor=reward_factor(task), skip_inactive_cost_scorer=True,
                                save_critic_matmuls=True, precomputed=True, paper_optimizer=args.native_point)
    collect = make_rollout(task, args.block_steps, record_latent=True)

    @jax.jit
    def update(state, batch, rng):
        return learner.learner_step(state, batch, rng, settings, args.microbatch)

    progress_path = folder / "training.json"
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else dict(steps=0, updates=0, rounds=[])
    replay = [learner.Batch(**msgpack_restore((folder / row["data"]).read_bytes())) for row in progress["rounds"]]
    if replay:
        state = jax.device_put(from_bytes(state, (folder / progress["state"]).read_bytes()))

    while progress["steps"] < args.rl_steps:
        index = len(replay)
        desired = args.rl_steps - progress["steps"]
        worlds = min(args.train_worlds, max(1, desired // (task.episodes * task.horizon)))
        random = np.random.default_rng([args.seed, 1400 + index])
        layouts, budgets, reset = release.scenarios(task, random, worlds, "train", key(args.seed, 1400 + index))
        started = perf_counter()
        trial = jax.device_get(collect(deployed(model, state, action_size), layouts, budgets, reset,
                                       key(args.seed, 1500 + index), np.int32(task.episodes)))
        batch = student_replay(trial, budgets, task.episodes)
        replay.append(batch)
        added = int(batch.valid.sum())
        steps = progress["steps"] + added
        wanted = steps * args.updates_per_100k // 100_000
        updates = progress["updates"]
        log(folder, dict(stage="collected", round=index + 1, steps=steps, updates=updates,
                         positive_cost_steps=int((batch.cost > 0).sum()), seconds=perf_counter() - started))
        stored = jax.device_put(jax.tree.map(lambda *parts: np.concatenate(parts, axis=0), *replay))
        while updates < wanted:
            rng = key(args.seed, 1600, updates)
            indices = jax.random.randint(rng, (args.batch_size,), 0, stored.valid.shape[0])
            current = jax.tree.map(lambda x: x[indices], stored)
            state, metrics = update(state, current, key(args.seed, 1700, updates))
            updates += 1
            if updates % 100 == 0 or updates == wanted:
                summary = {k: float(v) for k, v in jax.device_get(metrics).items()}
                log(folder, dict(stage="learning", steps=steps, updates=updates, **summary))
        row = dict(round=index + 1, steps=steps, updates=updates, data=f"replay-{index + 1:03}.msgpack")
        state_file = f"state-{index + 1:03}.msgpack"
        durable_bytes(folder / row["data"], to_bytes(batch._asdict()))
        durable_bytes(folder / state_file, to_bytes(state))
        previous = progress.get("state")
        progress = dict(steps=steps, updates=updates, rounds=[*progress["rounds"], row], state=state_file)
        atomic(progress_path, progress)
        if previous is not None:
            (folder / previous).unlink(missing_ok=True)

    policy = deployed(model, state, action_size)
    policy_path = folder / "policy.msgpack"
    durable_bytes(policy_path, to_bytes(policy))
    counts = dict(teacher_training=warm["teacher"]["steps"], pretrain_student=warm["student_steps"],
                  pretrain_teacher=warm["teacher_steps"], fine_tune_student=progress["steps"],
                  learner_updates=progress["updates"], policy_sha256=sha(policy_path),
                  encoder_before=frozen_hash(model), encoder_after=frozen_hash(policy))
    if counts["encoder_before"] != counts["encoder_after"]:
        raise RuntimeError("The BC+IP encoder changed during Student SCARED")
    if args.validation_worlds:
        random = np.random.default_rng([args.seed, 1800])
        layouts, budgets, reset = release.scenarios(task, random, args.validation_worlds, "train", key(args.seed, 1800))
        validation = jax.device_get(collect(policy, layouts, budgets, reset, key(args.seed, 1801),
                                            np.int32(task.episodes)))
        counts["validation_student"] = int(validation.student.valid.sum())
    atomic(folder / "fit.json", counts)
    return policy, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmstart", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--native-point", action="store_true")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-steps", type=int, default=16)
    parser.add_argument("--train-worlds", type=int, default=20)
    parser.add_argument("--validation-worlds", type=int, default=0)
    parser.add_argument("--eval-worlds", type=int)
    parser.add_argument("--eval-batch", type=int, default=20)
    parser.add_argument("--eval-cohorts", nargs="+")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--updates-per-100k", type=int, default=2500)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--horizon", type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.microbatch, args.updates_per_100k, args.train_worlds, args.block_steps) < 1 \
            or args.batch_size % args.microbatch or not args.native_point and args.baseline is None:
        parser.error("Specify valid batch sizes and the matching task protocol")
    jax.config.update("jax_default_matmul_precision", "high")
    warm = json.loads((args.warmstart / "warmstart.json").read_text())
    weights = args.warmstart / "warmstart.msgpack"
    if sha(weights) != warm["policy_sha256"]:
        raise ValueError("BC+IP warm-start digest differs")
    model = restored(weights)
    if "latent" not in model["params"] or "predictor" not in model["params"]:
        raise ValueError("Use the BC+Interaction Predictor stage checkpoint")
    args.rl_steps = args.total_steps - warm["teacher"]["steps"] - warm["student_steps"] - warm["teacher_steps"]
    if args.rl_steps <= 0:
        parser.error("The BC+IP stage must leave positive environment budget for Student SCARED")
    if args.native_point:
        from crax_native_point import NativeDarkPoint, configure_paper_model

        configure_paper_model()
        baseline = dict(config=dict(episodes=20, horizon=75, eval_worlds=100, eval_seed=20261126), metrics={})
        task = NativeDarkPoint(args.episodes or 20, args.horizon or 75)
    else:
        baseline = json.loads(args.baseline.read_text())
        config = baseline["config"]
        task = tasks.make_task(config["task"], args.episodes or config["episodes"], args.horizon or config["horizon"],
                               signed_budget=True, root_displacement_velocity=config["root_displacement_velocity"],
                               velocity_task_split=config["velocity_task_split"])
    args.method = "student_scared"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    settings.update(warmstart_sha256=warm["policy_sha256"], encoder_frozen=True)
    config_path = args.run_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Changing the warm start or SCARED settings requires a separate run")
    atomic(config_path, settings)
    if (args.run_dir / "result.json").exists():
        return
    started = perf_counter()
    fit_path = args.run_dir / "fit.json"
    if fit_path.exists():
        policy, fit = restored(args.run_dir / "policy.msgpack"), json.loads(fit_path.read_text())
    else:
        policy, fit = train(args, task, model, warm)
    scores = evaluate(args, task, policy, baseline)
    atomic(args.run_dir / "result.json", dict(completed=True, config=settings, trained=fit, metrics=scores,
                                             seconds=perf_counter() - started))
    log(args.run_dir, dict(stage="complete", **fit))


if __name__ == "__main__":
    main()
