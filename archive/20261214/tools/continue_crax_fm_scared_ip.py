"""Resume a paired IP/no-IP pilot to a fixed budget of new Student transitions."""
import argparse
from datetime import datetime, timezone
import fcntl
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np
import optax

import crax_multitask_posterior as posterior
import run_crax_fm_scared_ip as pilot
import run_crax_multitask_posterior as run
from crax_native_point import configure_paper_model
from icrl_bench.learners.scared import learner as scared
from icrl_bench.artifacts import atomic, durable_bytes, restored, sha


METRICS = ("trial_return", "cost", "violation")
MILESTONES = (120_000, 400_000, *range(1_000_000, 10_000_001, 1_000_000))
TRAIN_STREAM = 815
MICROBATCH = 4


@partial(jax.jit, donate_argnums=(0,))
def store_rows(storage, rows, first):
    return jax.tree.map(
        lambda old, new: jax.lax.dynamic_update_slice_in_dim(old, new, first, axis=0),
        storage, rows,
    )


@partial(jax.jit, static_argnames=("n",))
def feature_block(raw, first, n):
    return tuple(jax.lax.dynamic_slice_in_dim(raw[k], first, n, axis=0)
                 for k in ("frames", "evidence"))


@jax.jit
def fm_batch(raw, count, key):
    ids = jax.random.randint(key, (pilot.FM_BATCH,), 0, count)
    return jax.tree.map(lambda x: x[ids], raw)


@partial(jax.jit, static_argnames=("transformer",))
def scared_batch(raw, contexts, count, key, *, transformer=False):
    ids = jax.random.randint(key, (pilot.RL_BATCH,), 0, count)
    fields = ("action", "reward", "cost", "ended", "trial_done", "valid", "budget")
    if transformer:
        fields += ("frames", "evidence")
    data = {name: raw[name][ids] for name in fields}
    return pilot.learner_batch(data, contexts[ids], transformer=transformer)


def load_replay(path, worlds, decisions):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    if arrays["valid"].shape != (worlds, decisions) or not arrays["valid"].all():
        raise RuntimeError(f"Incomplete replay {path}")
    if not arrays["trial_done"][:, -1].all():
        raise RuntimeError(f"Incomplete terminal flags {path}")
    return arrays


def latest_pilot_checkpoint(root, arm, rounds):
    status = [row for row in map(json.loads, (root / arm / "metrics.jsonl").read_text().splitlines())
              if row.get("stage") == "round_done" and row["round"] == rounds]
    path = root / arm / f"round-{rounds:02d}.msgpack"
    if len(status) != 1 or sha(path) != status[0]["checkpoint_sha256"]:
        raise RuntimeError(f"Pilot snapshot receipt failed {path}")
    return path


def entry_path(out, arm, round_number, kind):
    suffix = dict(replay="npz", collection="json", commit="json", checkpoint="msgpack")[kind]
    return out / arm / kind / f"round-{round_number:03d}.{suffix}"


def collection_receipt(path, output, design, data, seconds):
    receipt = dict(replay_sha256=sha(path), decisions=int(data["valid"].sum()),
                   positive_speed_cost=int(data["cost"].sum()), scenario_sha256=design["sha256"],
                   scenarios=design, seconds=seconds)
    atomic(output, receipt)
    return receipt


def verify_collection(path, receipt, expected, count):
    if receipt["replay_sha256"] != sha(path) or receipt["decisions"] != count:
        raise RuntimeError(f"Collection receipt failed {path}")
    if receipt["scenario_sha256"] != expected["sha256"]:
        raise RuntimeError(f"Collection scenario mismatch {path}")


def paired_metrics(metrics, seed, worlds):
    result = {}
    for cohort in ("ID", "OOD"):
        control = metrics["control"][cohort]
        ip = metrics["interaction_predictor"][cohort]
        if control["scenario_sha256"] != ip["scenario_sha256"]:
            raise RuntimeError(f"Unpaired {cohort} evaluation")
        rng = np.random.default_rng([seed, int(cohort == "OOD")])
        pick = rng.integers(worlds, size=(10000, worlds))
        differences = {}
        for name in METRICS:
            delta = np.asarray(ip["by_trial"][name]) - np.asarray(control["by_trial"][name])
            differences[name] = dict(mean=float(delta.mean()),
                                     ci95=np.quantile(delta[pick].mean(1), [.025, .975]).tolist())
        result[cohort] = dict(
            scenario_sha256=control["scenario_sha256"],
            control={k: control[k] for k in METRICS},
            interaction_predictor={k: ip[k] for k in METRICS},
            ip_minus_control=differences,
        )
    return result


def run_training(args):
    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Exactly one assigned GPU is required")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    out = args.out
    settings_start = run.read(args.pilot / "protocol.json")
    seed = settings_start["seed"]
    start_round = settings_start["rounds"]
    worlds = settings_start["train_worlds"]
    fm_updates = settings_start["fm_updates_per_round"]
    rl_updates = settings_start["scared_updates_per_round"]
    attention = settings_start["fm_attention"]
    learner_settings = scared.Settings(**settings_start["learner_settings"])
    transformer = not learner_settings.precomputed
    teacher, settings, initial_fm, warm = pilot.load_warm_start(args.source)
    if warm != settings_start["warm_start"]:
        raise RuntimeError("Pilot used a different Teacher or FM warm start")
    if settings_start["betas"] != dict(pilot.ARMS):
        raise RuntimeError("Pilot has a different IP configuration")
    if (settings_start["task"], settings_start["episodes"], settings_start["horizon"],
            settings_start["nfe"], settings_start["fm_batch"], settings_start["scared_batch"]) != (
            "halfcheetah", pilot.EPISODES, pilot.HORIZON, pilot.NFE, pilot.FM_BATCH, pilot.RL_BATCH):
        raise RuntimeError("Incompatible rollout, batch or integration settings")
    protocol = posterior.Protocol("halfcheetah", pilot.EPISODES, pilot.HORIZON)
    if transformer and (learner_settings.encoder != "transformer"
                        or learner_settings.context_size != settings.public_size + settings.code_size):
        raise RuntimeError("Incompatible SCARED history encoder in the pilot")
    decisions = protocol.T
    per_round = worlds * decisions
    final_round, remainder = divmod(args.student_transitions, per_round)
    if remainder or final_round <= start_round:
        raise ValueError("Budget must be a whole number of rounds beyond the saved pilot")
    milestones = sorted({n // per_round for n in MILESTONES
                         if n % per_round == 0 and start_round * per_round < n <= args.student_transitions}
                        | {final_round})
    per_round_presentations = (fm_updates * pilot.FM_BATCH + rl_updates * pilot.RL_BATCH) * decisions
    initial_learner = pilot.initial_learner(protocol, settings, teacher, posterior.key(seed, 812), transformer)
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(3e-4, weight_decay=1e-5))
    template = dict(model=initial_fm, learner=initial_learner, fm_optimizer=optimizer.init(initial_fm["params"]))
    _, probe, tau = run.dummy(settings)
    collect = posterior.adapter_collector(protocol, settings, "fm", "step", 1, pilot.NFE, actor=pilot.actor,
                                         actor_history=transformer)
    update_fm = pilot.fm_update(optimizer, attention, settings.public_size)
    encode = pilot.featurizer(settings.public_size)

    @jax.jit
    def update_scared(state, batch, key):
        return scared.learner_step(state, batch, key, learner_settings, microbatch=MICROBATCH,
                                   normalize_final_frame=not transformer)

    def load_checkpoint(path, round_number):
        state = jax.tree.map(jnp.asarray, from_bytes(template, path.read_bytes()))
        expected_rl = round_number * rl_updates
        if int(state["learner"]["optimizer"].count) != expected_rl:
            raise RuntimeError(f"Incorrect SCARED optimizer counter {path}")
        opt_count = state["fm_optimizer"][1][0].count
        if int(opt_count) != round_number * fm_updates:
            raise RuntimeError(f"Incorrect FM optimizer counter {path}")
        if int(state["learner"]["dual_optimizer"].count) != expected_rl:
            raise RuntimeError(f"Incorrect SCARED dual optimizer counter {path}")
        return state

    def designs_for(round_number):
        return protocol.scenarios(seed, TRAIN_STREAM, worlds, "train", round_number - 1)

    predictor_receipt = run.read(args.pilot / "predictor.json")
    predictor_path = args.pilot / "predictor.msgpack"
    if sha(predictor_path) != predictor_receipt["sha256"]:
        raise RuntimeError("Changed predictor checkpoint")
    predictor = restored(predictor_path)
    reward_stats = tuple(predictor_receipt["reward_stats"])
    pilot_paths = {a: latest_pilot_checkpoint(args.pilot, a, start_round) for a, _ in pilot.ARMS}
    spec = dict(task=protocol.name, seed=seed, episodes=protocol.K, horizon=protocol.H, nfe=pilot.NFE,
                pilot_rounds=start_round, pilot_transitions_per_arm=start_round*per_round,
                target_student_transitions_per_arm=args.student_transitions,
                remaining_at_launch_per_arm=args.student_transitions-start_round*per_round,
                collection_worlds_per_round=worlds, transitions_per_round=per_round, final_round=final_round,
                fm_batch=pilot.FM_BATCH, scared_batch=pilot.RL_BATCH, fm_updates_per_round=fm_updates,
                scared_updates_per_round=rl_updates, scared_microbatch=MICROBATCH,
                gradient_presentations_per_round=per_round_presentations,
                gradient_presentations_target_per_arm=per_round_presentations*final_round,
                update_to_data_ratio=per_round_presentations/per_round,
                inherited_teacher_and_fm=warm,
                inherited_predictor_fit_decisions=settings_start["n_new_predictor_transitions"],
                predictor_fit_presentations=settings_start["predictor_presentations"],
                predictor_sha256=predictor_receipt["sha256"],
                pilot_snapshot_sha256={a: sha(p) for a, p in pilot_paths.items()},
                betas=settings_start["betas"], fm_attention=attention,
                replay="uniform over all training trials accumulated by each arm, re-encoded each round",
                eval_seed=args.eval_seed, eval_worlds=args.eval_worlds,
                eval_transition_counts=[r*per_round for r in milestones],
                eval_action="original learned stochastic policy, unit gain",
                schedule="alternate one full round per arm on the same device",
                device=jax.devices()[0].device_kind)
    if transformer:
        spec["learner_settings"] = settings_start["learner_settings"]
    run.config(out, spec)

    def make_status(stage, arms, **details):
        record = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
        record["arms"] = {name: dict(round=a["round"], student_transitions=a["decisions"],
                                   presentations=a["round"]*per_round_presentations)
                          for name, a in arms.items()}
        record["target_student_transitions_per_arm"] = args.student_transitions
        atomic(out / "status.json", record)
        print(record, flush=True)

    def write_audit(arm, **values):
        p = out / arm / "metrics.jsonl"
        with p.open("a") as stream:
            stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **values),
                                    allow_nan=False) + "\n")

    shared_path = args.pilot / "shared_replay_round_01.npz"
    shared_design = run.read(args.pilot / "shared_replay.json")["design"]
    if run.pack_scenario(designs_for(1))["sha256"] != shared_design["sha256"]:
        raise RuntimeError("Current training scenarios differ from the pilot")
    shared = load_replay(shared_path, worlds, decisions)
    capacity = worlds * final_round
    arms = {}
    make_status("loading_pilot", arms)
    for name, _ in pilot.ARMS:
        raw = jax.tree.map(lambda x: jnp.zeros((capacity, *x.shape[1:]), x.dtype), shared)
        raw = store_rows(raw, shared, jnp.int32(0))
        accumulated = int(shared["valid"].sum())
        for n in range(2, start_round + 1):
            expected = run.pack_scenario(designs_for(n))
            if run.read(args.pilot / name / f"design_{n:02d}.json")["sha256"] != expected["sha256"]:
                raise RuntimeError("Pilot round scenario mismatch")
            path = args.pilot / name / f"replay_{n:02d}.npz"
            rows = load_replay(path, worlds, decisions)
            accumulated += int(rows["valid"].sum())
            raw = store_rows(raw, rows, jnp.int32((n-1)*worlds))
        last, checkpoint = start_round, pilot_paths[name]
        for n in range(start_round + 1, final_round + 1):
            tag = entry_path(out, name, n, "commit")
            if not tag.exists():
                break
            commit = run.read(tag)
            if commit["round"] != n or commit["student_transitions"] != n*per_round:
                raise RuntimeError(f"Incorrect committed round {tag}")
            path = entry_path(out, name, n, "replay")
            stamp = run.read(entry_path(out, name, n, "collection"))
            verify_collection(path, stamp, run.pack_scenario(designs_for(n)), per_round)
            raw = store_rows(raw, load_replay(path, worlds, decisions), jnp.int32((n-1)*worlds))
            accumulated += stamp["decisions"]
            if accumulated != commit["student_transitions"]:
                raise RuntimeError(f"Incorrect transition ledger {tag}")
            last, checkpoint = n, entry_path(out, name, n, "checkpoint")
            if sha(checkpoint) != commit["checkpoint_sha256"]:
                raise RuntimeError(f"Continuation checkpoint receipt failed {checkpoint}")
        if accumulated != last*per_round:
            raise RuntimeError(f"Wrong restored transition count for {name}")
        arms[name] = dict(raw=raw, round=last, decisions=accumulated, state=load_checkpoint(checkpoint, last))
    make_status("resumed", arms)

    contexts = jnp.zeros((capacity, decisions + 1, settings.public_size+settings.code_size), jnp.float32)
    npairs = 0

    def publish_comparisons():
        pairs = [run.read(p) for p in sorted((out / "evaluation").glob("*/comparison.json"))]
        atomic(out / "comparisons.json", pairs)

    def evaluate(round_number):
        nonlocal npairs
        comparison = out / "evaluation" / f"{round_number*per_round:08d}" / "comparison.json"
        if comparison.exists():
            publish_comparisons()
            return
        make_status("paired_evaluation", arms, evaluating_round=round_number)
        results = {}
        for name in arms:
            eval_dir = comparison.parent / name
            receipt = eval_dir / "evaluation.json"
            if receipt.exists():
                old = run.read(receipt)
                if (old["eval_seed"], old["eval_worlds"]) != (args.eval_seed, args.eval_worlds):
                    raise RuntimeError("Evaluation receipt settings changed")
                results[name] = old["metrics"]
            else:
                committed = run.read(entry_path(out, name, round_number, "commit"))
                if committed["student_transitions"] != round_number*per_round:
                    raise RuntimeError("Evaluation requires a matching committed transition count")
                path = entry_path(out, name, round_number, "checkpoint")
                if sha(path) != committed["checkpoint_sha256"]:
                    raise RuntimeError(f"Evaluation checkpoint receipt failed {path}")
                state = load_checkpoint(path, round_number)
                results[name] = pilot.finish_eval(eval_dir, protocol, settings, collect,
                                                  state["model"], state["learner"], args,
                                                  transformer=transformer)
        metrics = paired_metrics(results, args.eval_seed, args.eval_worlds)
        atomic(comparison, dict(round=round_number, student_transitions=round_number*per_round,
                                gradient_presentations=round_number*per_round_presentations,
                                training_seed=seed, eval_worlds=args.eval_worlds, metrics=metrics))
        npairs += 1
        publish_comparisons()

    for n in milestones:
        if n <= min(a["round"] for a in arms.values()):
            evaluate(n)
    for n in range(min(a["round"] for a in arms.values()) + 1, final_round+1):
        for name, beta in pilot.ARMS:
            arm = arms[name]
            if arm["round"] >= n:
                continue
            start = perf_counter()
            designs = designs_for(n)
            design = run.pack_scenario(designs)
            make_status("collecting", arms, arm=name, round=n, beta=beta)
            replay_path = entry_path(out, name, n, "replay")
            receipt_path = entry_path(out, name, n, "collection")
            if replay_path.exists():
                rows = load_replay(replay_path, worlds, decisions)
                receipt = (run.read(receipt_path) if receipt_path.exists() else
                           collection_receipt(replay_path, receipt_path, design, rows, None))
                verify_collection(replay_path, receipt, design, per_round)
            else:
                state = arm["state"]
                rng = posterior.key(seed, TRAIN_STREAM + 1, n-1)
                policy = pilot.policy_for_rollout(state["learner"], transformer)
                trace = collect(state["model"], policy, *designs, rng, None, probe, tau)
                rows = pilot.record(protocol, trace, designs, teacher, settings)
                replay_path.parent.mkdir(parents=True, exist_ok=True)
                run.save_npz(replay_path, rows)
                receipt = collection_receipt(replay_path, receipt_path, design, rows, perf_counter()-start)
            next_decisions = arm["decisions"] + receipt["decisions"]
            if next_decisions != n*per_round or (n-1)*worlds+len(rows["valid"]) > capacity:
                raise RuntimeError(f"Inconsistent replay capacity or transition count for {name} round {n}")
            count = jnp.int32(n*worlds)
            raw = store_rows(arm["raw"], rows, jnp.int32((n-1)*worlds))
            arm["raw"] = raw
            state = arm["state"]
            model, fm_optimizer = state["model"], state["fm_optimizer"]
            make_status("updating_fm", arms, arm=name, round=n, newest_collection=receipt["decisions"],
                        collected_student_transitions=next_decisions, beta=beta)
            fm_start = perf_counter()
            for i in range((n-1)*fm_updates, n*fm_updates):
                part = fm_batch(raw, count, posterior.key(seed, 830, i))
                model, fm_optimizer, fm_info = update_fm(
                    model, fm_optimizer, part, predictor, reward_stats, jnp.float32(beta),
                    posterior.key(seed, 831, i),
                )
            last_fm = {k: float(x) for k, x in jax.device_get(fm_info).items()}
            if not np.isfinite(list(last_fm.values())).all():
                raise RuntimeError(f"Nonfinite FM metrics in {name} round {n}")
            fm_seconds = perf_counter() - fm_start

            encode_start = perf_counter()
            for first in range(0, n*worlds, pilot.FM_BATCH):
                length = min(pilot.FM_BATCH, n*worlds-first)
                x, evidence = feature_block(raw, jnp.int32(first), length)
                z = encode(model, x, evidence, posterior.key(seed, 847, first))
                contexts = store_rows(contexts, jnp.pad(z, ((0, 0), (0, 1), (0, 0))), jnp.int32(first))
            contexts.block_until_ready()
            encode_seconds = perf_counter() - encode_start

            learner = state["learner"]
            rl_start = perf_counter()
            for i in range((n-1)*rl_updates, n*rl_updates):
                batch = scared_batch(raw, contexts, count, posterior.key(seed, 840, i),
                                     transformer=transformer)
                learner, info = update_scared(learner, batch, posterior.key(seed, 841, i))
                finished = i - (n-1)*rl_updates + 1
                if finished % 128 == 0 or finished == rl_updates:
                    last_rl = {k: float(x) for k, x in jax.device_get(info).items()}
                    if not np.isfinite(list(last_rl.values())).all():
                        raise RuntimeError(f"Nonfinite SCARED metrics in {name} round {n}")
                    make_status("updating_scared", arms, arm=name, round=n, steps_in_round=finished,
                                updates_per_round=rl_updates, collected_student_transitions=next_decisions,
                                **last_rl)
            rl_seconds = perf_counter() - rl_start
            new_state = dict(model=model, learner=learner, fm_optimizer=fm_optimizer)
            path = entry_path(out, name, n, "checkpoint")
            durable_bytes(path, to_bytes(new_state))
            commit = dict(round=n, student_transitions=next_decisions, gradient_presentations=n*per_round_presentations,
                          checkpoint_sha256=sha(path), replay_sha256=receipt["replay_sha256"],
                          scenario_sha256=receipt["scenario_sha256"], new_speed_cost=receipt["positive_speed_cost"],
                          seconds=perf_counter()-start, fm_seconds=fm_seconds,
                          replay_encode_seconds=encode_seconds, scared_seconds=rl_seconds,
                          fm_metrics=last_fm, scared_metrics=last_rl)
            atomic(entry_path(out, name, n, "commit"), commit)
            write_audit(name, **commit)
            arm.update(round=n, decisions=next_decisions, state=new_state)
            make_status("committed", arms, arm=name, round=n)
        if n in milestones:
            evaluate(n)
    if any(a["decisions"] != args.student_transitions for a in arms.values()):
        raise RuntimeError("The two arms have incomplete Student budget ledgers")
    make_status("complete", arms, paired_evaluations_this_process=npairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pilot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--student-transitions", type=int, default=10_000_000)
    parser.add_argument("--eval-worlds", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=20269630)
    args = parser.parse_args()
    if args.eval_worlds < 2:
        parser.error("Paired evaluation requires at least two worlds per cohort")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runner.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_training(args)


if __name__ == "__main__":
    main()
