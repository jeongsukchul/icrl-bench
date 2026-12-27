"""Joint off-policy adaptation from the safe ASTEROID native Point teacher."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np

from crax_belief_point import PointBeliefCollector
from crax_native_point import configure_paper_model
import run_crax_belief_ppo as protocol
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import joint
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WARMSTART = ROOT / "runs/CRAX_Belief_PPO_Lag_20261202/seed_42/warmstart"
DEFAULT_VALIDATION = DEFAULT_WARMSTART.parent / "teacher_ppo/belief-data-001.npz"


def pack_tokens(token, valid, budgets, episodes):
    """Store the public *executed* transition and the actual causal next state.

    A trial has no real next-state action after its terminal transition. That
    extra frame is zero padded; both reward and cost targets mask it out.
    At an inner reset the following action uses the wrapper observation as
    recorded, rather than inventing a new reset observation.
    """
    token = np.asarray(token, np.float32)
    valid = np.asarray(valid, bool)
    lengths = valid.sum(1)
    if not np.all(valid == (np.arange(valid.shape[1])[None] < lengths[:, None])):
        raise ValueError("Only complete contiguous trials may enter replay")
    reset = (token[..., -1] > 0) & valid
    terminal = reset & (np.cumsum(reset, axis=1) == episodes)
    if not np.all(reset.sum(1) == episodes) or not np.all(terminal[np.arange(len(valid)), lengths - 1]):
        raise ValueError("Each trial must contain all of its inner episodes")
    if not np.allclose(token[:, 0, 23], budgets):
        raise ValueError("Initial budget differs from the executed initial state")
    next_valid = valid[:, 1:]
    np.testing.assert_array_equal(token[:, :-1, 28:51][next_valid], token[:, 1:, :23][next_valid])
    return joint.Batch(
        np.pad(token, ((0, 0), (1, 0), (0, 0))),
        np.pad(token[..., :23], ((0, 0), (0, 1), (0, 0))),
        np.pad(token[..., 23], ((0, 0), (0, 1))),
        token[..., 24:26], token[..., 26], token[..., 27],
        reset, terminal, valid, np.asarray(budgets, np.float32))


def cache_context(batch, state, chunk=4):
    encode = jax.jit(joint.encode)
    parts = []
    for i in range(0, len(batch.valid), chunk):
        part = jax.tree.map(lambda x: x[i:i + chunk], batch)
        parts.append(np.asarray(encode(state["params"], state["spectral"], state["input_norm"], part)))
    return batch._replace(cached_context=np.concatenate(parts, axis=0))


class Replay:
    """Fixed-size device ring; raw complete trials are stored on disk separately."""

    def __init__(self, capacity):
        self.capacity, self.count, self.storage = capacity, 0, None
        self.insert = jax.jit(lambda storage, rows, ids: jax.tree.map(lambda x, y: x.at[ids].set(y), storage, rows),
                              donate_argnums=(0,))

    def add(self, batch):
        if len(batch.valid) > self.capacity:
            raise ValueError("A collection must fit in the replay ring")
        if self.storage is None:
            self.storage = jax.tree.map(lambda x: jnp.zeros((self.capacity, *x.shape[1:]), x.dtype), batch)
        indices = (np.arange(len(batch.valid), dtype=np.int32) + self.count) % self.capacity
        self.storage = self.insert(self.storage, jax.device_put(batch), indices)
        self.count += len(batch.valid)

    @property
    def size(self):
        return min(self.count, self.capacity)


def save_replay(path, token, valid, budgets, native_seeds):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, token=token, valid=valid, budgets=budgets, native_seeds=native_seeds)
    pending.replace(path)


def load_replay(path, episodes):
    with np.load(path, allow_pickle=False) as data:
        return pack_tokens(data["token"], data["valid"], data["budgets"], episodes)


def replay_metrics(batch, episodes):
    index = np.cumsum(batch.reset, axis=1) - batch.reset
    own = icrl.Step(batch.observation[:, :-1], batch.budget[:, :-1], batch.action,
                    batch.reward, batch.cost, index, batch.reset, batch.valid, np.zeros_like(batch.reward))
    return protocol.episode_metrics(SimpleNamespace(trial=SimpleNamespace(student=own),
                                                    initial_budget=batch.initial_budget), episodes)


def behavior_digest(state):
    model = joint.deployed(state)
    # Predictor parameters and Q heads do not affect executed actions.
    actual = {k: model["params"][k] for k in ("encoder", "latent", "actor")}
    return hashlib.sha256(to_bytes(dict(params=actual, spectral=model["spectral"], norm=model["norm"]))).hexdigest()


def checked_initial_replay(args, warm):
    if args.initial_replay is None:
        return None
    path = args.initial_replay
    source = path.parent
    config = json.loads((source / "config.json").read_text())
    progress = json.loads((source / "training.json").read_text())
    row = progress["rounds"][0]
    digest = sha(path)
    if row["collected_with_updates"] != 0 or row["replay"] != path.name or row["replay_sha256"] != digest:
        raise ValueError("Import only the verified first, unupdated behavior-policy replay")
    expected_warm = None if args.scratch else warm["policy_sha256"]
    if (config["warmstart_sha256"] != expected_warm or
            config["public_norm_source_sha256"] != warm["policy_sha256"]):
        raise ValueError("The initial replay came from another policy initialization")
    for name in ("seed", "episodes", "horizon", "num_envs", "scratch"):
        if config[name] != getattr(args, name):
            raise ValueError(f"Initial replay source differs in {name}")
    return dict(path=str(path), sha256=digest, collected_with_updates=0,
                source_behavior_digest=row.get("behavior_policy_sha256"),
                source_config_sha256=sha(source / "config.json"),
                legacy_provenance=(row.get("behavior_policy_sha256") is None))


def checkpoint(folder, state, progress):
    old = progress.get("checkpoint")
    name = f"learner-{len(progress['rounds']):03d}-{progress['learner_updates']:07d}.msgpack"
    path = folder / name
    durable_bytes(path, to_bytes(state))
    progress.update(checkpoint=name, checkpoint_sha256=sha(path))
    atomic(folder / "training.json", progress)
    if old and old != name:
        (folder / old).unlink(missing_ok=True)


def policy_deltas(a, b):
    changes = {}
    for name in ("encoder", "latent", "actor", "predictor"):
        before, after = jax.tree.leaves(a["params"][name]), jax.tree.leaves(b["params"][name])
        changes[name] = dict(changed_leaves=sum(not np.array_equal(x, y) for x, y in zip(before, after, strict=True)),
                             l2=float(math.sqrt(sum(float(np.sum(np.square(np.asarray(x) - np.asarray(y), dtype=np.float64)))
                                                     for x, y in zip(before, after, strict=True)))))
    changes["normalizer_identical"] = all(np.array_equal(x, y) for x, y in zip(
        jax.tree.leaves(a["norm"]), jax.tree.leaves(b["norm"]), strict=True))
    changes["spectral_identical"] = all(np.array_equal(x, y) for x, y in zip(
        jax.tree.leaves(a["spectral"]), jax.tree.leaves(b["spectral"]), strict=True))
    return changes


def train(args, collector):
    folder = args.run_dir
    common, warm = protocol.verified_model(args.warmstart)
    inherited = protocol.counts_sum([warm] if not args.scratch else [])
    start_model = common
    if args.scratch:
        start_model = icrl.initial_model(protocol.key(args.seed, 100), 23, 2, 32)
        start_model = dict(start_model, norm=common["norm"])
    rl_budget = args.steps - protocol.logical_steps(inherited)
    if rl_budget <= 0:
        raise ValueError("No budget left for off-policy Student learning")
    settings = joint.Settings(episodes=args.episodes, joint=not args.freeze_encoder,
                              learning_rate=args.learning_rate, encoder_lr_ratio=args.encoder_lr_ratio,
                              ip_weight=args.ip_weight, reward_mean=float(common["norm"]["mu"][26]),
                              reward_std=max(.05, float(jnp.sqrt(jnp.maximum(common["norm"]["nu"][26] -
                                                                            common["norm"]["mu"][26] ** 2, 0.)))),
                              dual_rate=args.dual_rate, initial_lambda=args.initial_lambda,
                              warmup_updates=args.warmup_updates, critic_warmup_updates=args.critic_warmup_updates,
                              detach_td_encoder=args.detach_td_encoder)
    planned = args.total_updates or math.ceil(rl_budget * args.updates_per_100k / 100000)
    planned = math.ceil(planned / args.block_updates) * args.block_updates
    replay_origin = checked_initial_replay(args, warm)
    extra = dict(method="explicit_joint_scared" if settings.joint else "explicit_frozen_scared",
                 warmstart_sha256=None if args.scratch else warm["policy_sha256"],
                 public_norm_source_sha256=warm["policy_sha256"], settings=settings.__dict__,
                 gammas=net.GAMMAS, reward_critics=net.CRITICS, cost_critics=net.CRITICS,
                 cost_bootstrap="inner_reset", reward_bootstrap="outer_trial", replay_complete_trials=True,
                 replay_penalty="released empirical per-trial budget excess, global max positive dual",
                 scorer_gradient_clipping="retained reference implementation",
                 target_representation="current encoder, stop gradient", actor_dropout=0.,
                 planned_rl_updates=planned, initial_training_counts=inherited,
                 inherited_bc_updates=0 if args.scratch else sum(x["updates"] for x in warm["rounds"]),
                 privileged_actor=False, privileged_critics=False, teacher_interventions=False,
                 validation_source_sha256=sha(args.validation_replay) if args.validation_worlds else None,
                 validation_used_for_model_selection=False,
                 initial_replay_provenance=replay_origin,
                 policy_warmup_after_critic=True, ip_input_order="observation,budget,action,latent")
    # JSON turns tuples into lists; maintain exact config equality on resume.
    extra["gammas"] = list(extra["gammas"])
    protocol.save_config(folder, args, extra)
    if (folder / "fit.json").exists():
        protocol.verified_model(folder)
        return
    started = perf_counter()
    state = joint.initial_state(start_model, protocol.key(args.seed, 771), settings)
    base = joint.deployed(state)
    initial_behavior = behavior_digest(state)
    if replay_origin and replay_origin["source_behavior_digest"] is not None:
        if initial_behavior != replay_origin["source_behavior_digest"]:
            raise ValueError("Imported first replay has a different behavior-policy digest")
    validate = None
    validation_seeds = set()
    if args.validation_worlds:
        with np.load(args.validation_replay, allow_pickle=False) as archive:
            n = min(args.validation_worlds, len(archive["valid"]))
            validation = jax.device_put(pack_tokens(archive["token"][:n], archive["valid"][:n],
                                                    archive["budgets"][:n], args.episodes))
            validation_seeds = set(map(int, archive["native_seeds"][:n]))
        initial_context = jax.jit(joint.encode)(state["params"], state["spectral"], state["input_norm"],
                                               validation)[:, :-1]
        initial_mean, initial_logstd = net.actor_distribution(state["params"]["heads"], "actor",
                                                             initial_context, primary=True, activation=jax.nn.elu)
        validate_step = joint.make_validation(settings)
        def validate(current, updates):
            values = validate_step(current, validation, initial_context, initial_mean, initial_logstd)
            log(folder, dict(stage="validation", updates=updates, worlds=n,
                             **{name: float(x) for name, x in jax.device_get(values).items()}))
    replay = Replay(args.replay_trials)
    update = joint.make_replay_update(settings, args.batch_size, args.microbatch, args.block_updates)
    status = folder / "training.json"
    progress = dict(rounds=[], new_student_steps=0, learner_updates=0, sampled_transitions=0,
                    collect_seconds=0., learning_seconds=0., session_seconds=0., imported_replay_steps=0)
    if status.exists():
        progress = json.loads(status.read_text())
        saved = folder / progress["checkpoint"]
        if sha(saved) != progress["checkpoint_sha256"]:
            raise RuntimeError("Off-policy learner resume checkpoint is corrupt")
        state = jax.device_put(from_bytes(state, saved.read_bytes()))
        for row in progress["rounds"]:
            path = folder / row["replay"]
            if sha(path) != row["replay_sha256"]:
                raise RuntimeError("Off-policy trial replay changed")
            batch = load_replay(path, args.episodes)
            replay.add(batch if settings.joint else cache_context(batch, state))
    else:
        checkpoint(folder, state, progress)
        if validate is not None:
            validate(state, 0)

    inherited_seconds = float(progress.get("session_seconds", 0.))
    while True:
        # Finish the last committed collection's updates before collecting more.
        wanted = min(planned, int(progress["new_student_steps"] / rl_budget * planned))
        wanted = wanted // args.block_updates * args.block_updates
        if progress["new_student_steps"] >= rl_budget:
            wanted = planned
        while progress["learner_updates"] < wanted:
            index = progress["learner_updates"]
            begin = perf_counter()
            state, metrics = update(state, replay.storage, np.int32(replay.size), protocol.key(args.seed, 775, index))
            measure = jax.device_get(metrics)
            elapsed = perf_counter() - begin
            avg = {name: float(np.mean(value)) for name, value in measure.items()}
            if not all(np.isfinite(x).all() for x in measure.values()):
                raise RuntimeError(f"Nonfinite off-policy Student update at {index}")
            progress["learner_updates"] += args.block_updates
            progress["sampled_transitions"] += int(measure["sampled_transitions"].sum())
            progress["learning_seconds"] += elapsed
            progress["session_seconds"] = inherited_seconds + perf_counter() - started
            if (index == 0 or progress["learner_updates"] == wanted or
                    progress["learner_updates"] // args.log_every != index // args.log_every):
                log(folder, dict(stage="learning", round=len(progress["rounds"]),
                                 steps=protocol.logical_steps(inherited) + progress["new_student_steps"],
                                 new_student_steps=progress["new_student_steps"], updates=progress["learner_updates"],
                                 target_updates=planned, replay_trials=replay.size,
                                 update_seconds=elapsed / args.block_updates,
                                 total_sampled_transitions=progress["sampled_transitions"], **avg))
            if (progress["learner_updates"] == wanted or
                    progress["learner_updates"] // args.checkpoint_every != index // args.checkpoint_every):
                checkpoint(folder, state, progress)
                if validate is not None:
                    validate(state, progress["learner_updates"])
        if progress["new_student_steps"] >= rl_budget:
            break
        index = len(progress["rounds"])
        begin = perf_counter()
        worlds = args.num_envs
        if progress["rounds"]:
            last = progress["rounds"][-1]
            avg_steps = last["active_steps"] / last["worlds"]
            remaining = rl_budget - progress["new_student_steps"]
            if remaining < last["active_steps"]:
                worlds = max(1, min(worlds, math.ceil(remaining / avg_steps)))
        random = np.random.default_rng([args.seed, 17800 + index])
        layouts, budgets, seeds = collector.task.native_scenarios(random, worlds, "train")
        if validation_seeds.intersection(map(int, seeds)):
            raise RuntimeError("Training and fixed validation maps overlap")
        imported = index == 0 and args.initial_replay is not None
        behavior = behavior_digest(state)
        if imported:
            with np.load(args.initial_replay, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["native_seeds"], seeds)
                np.testing.assert_array_equal(data["budgets"], budgets)
                token, valid = data["token"], data["valid"]
            if token.shape[:2] != (worlds, args.episodes * args.horizon):
                raise ValueError("Initial shared replay has a different trial shape")
            batch = pack_tokens(token, valid, budgets, args.episodes)
            measured = replay_metrics(batch, args.episodes)
        else:
            roll = collector.collect(joint.deployed(state), layouts, budgets, seeds,
                                     protocol.key(args.seed, 781, index), privileged=False)
            token, valid = roll.trial.token, roll.trial.student.valid
            batch = pack_tokens(token, valid, budgets, args.episodes)
            if not np.array_equal(batch.action, roll.trial.student.action):
                raise RuntimeError("Replay action alignment differs from the collector")
            measured = protocol.episode_metrics(roll, args.episodes)
        added = int(batch.valid.sum())
        path = folder / f"replay-{index + 1:03d}.npz"
        save_replay(path, token, valid, budgets, seeds)
        replay.add(batch if settings.joint else cache_context(batch, state))
        elapsed = perf_counter() - begin
        row = dict(round=index + 1, replay=path.name, replay_sha256=sha(path),
                   collected_with_updates=progress["learner_updates"], collect_seconds=elapsed,
                   imported_replay=imported, behavior_policy_sha256=behavior, **measured)
        progress["rounds"].append(row)
        progress["new_student_steps"] += added
        if imported:
            progress["imported_replay_steps"] += added
        progress["collect_seconds"] += elapsed
        progress["session_seconds"] = inherited_seconds + perf_counter() - started
        log(folder, dict(stage="collected", steps=protocol.logical_steps(inherited) + progress["new_student_steps"],
                         new_student_steps=progress["new_student_steps"], updates=progress["learner_updates"],
                         **row))
        checkpoint(folder, state, progress)
    model = joint.deployed(state)
    deltas = policy_deltas(base, model)
    if not settings.joint and any(deltas[k]["changed_leaves"] for k in ("encoder", "latent")):
        raise RuntimeError("The frozen representation control changed")
    if settings.joint and not all(deltas[k]["changed_leaves"] for k in ("encoder", "latent", "actor")):
        raise RuntimeError("The intended joint Student training was not applied")
    totals = dict(inherited, student_steps=inherited["student_steps"] + progress["new_student_steps"])
    progress.update(totals, lambda_final=float(state["lagrange"]), parameter_audit=deltas,
                    replay_worlds=replay.count, replay_buffer_worlds=replay.size,
                    sample_reuse=progress["sampled_transitions"] / progress["new_student_steps"])
    checkpoint(folder, state, progress)
    protocol.finish(folder, model, progress, started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--warmstart", type=Path, default=DEFAULT_WARMSTART)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--initial-replay", type=Path, help="Reuse a verified first-policy rollout in a matched ablation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=300000)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=75)
    p.add_argument("--num-envs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--total-updates", type=int)
    p.add_argument("--updates-per-100k", type=int, default=3333)
    p.add_argument("--block-updates", type=int, default=8)
    p.add_argument("--warmup-updates", type=int, default=500)
    p.add_argument("--critic-warmup-updates", type=int, default=500)
    p.add_argument("--detach-td-encoder", action="store_true")
    p.add_argument("--replay-trials", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--encoder-lr-ratio", type=float, default=1.)
    p.add_argument("--initial-lambda", type=float, default=0.)
    p.add_argument("--dual-rate", type=float, default=3e-5)
    p.add_argument("--ip-weight", type=float, default=.1)
    p.add_argument("--log-every", type=int, default=64)
    p.add_argument("--checkpoint-every", type=int, default=128)
    p.add_argument("--validation-replay", type=Path, default=DEFAULT_VALIDATION)
    p.add_argument("--validation-worlds", type=int, default=4)
    p.add_argument("--eval-worlds", type=int, default=100)
    p.add_argument("--eval-batch", type=int, default=20)
    p.add_argument("--eval-cohorts", nargs="+", choices=("ID", "OOD"), default=("ID", "OOD"))
    p.add_argument("--evaluate-after", action="store_true")
    args = p.parse_args()
    if (min(args.steps, args.episodes, args.horizon, args.num_envs, args.batch_size, args.microbatch,
            args.updates_per_100k, args.block_updates, args.replay_trials, args.log_every,
            args.checkpoint_every) <= 0 or args.batch_size % args.microbatch or args.initial_lambda < 0 or
            args.dual_rate < 0 or args.encoder_lr_ratio < 0 or args.learning_rate <= 0 or args.ip_weight < 0 or
            args.critic_warmup_updates < 0):
        p.error("Invalid replay, optimizer or cost settings")
    if args.total_updates is not None and args.total_updates <= 0:
        p.error("Specify a positive update count")
    jax.config.update("jax_default_matmul_precision", "high")
    configure_paper_model()
    collector = PointBeliefCollector(args.episodes, args.horizon)
    args.ablate_belief = False
    args.evaluation_output = None
    try:
        train(args, collector)
        if args.evaluate_after:
            protocol.evaluate(args, collector)
    finally:
        collector.close()


if __name__ == "__main__":
    main()
