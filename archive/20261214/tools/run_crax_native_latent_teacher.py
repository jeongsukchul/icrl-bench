"""Train and evaluate a native Point teacher before any history/FM adaptation.

Complete independently sampled tasks per PPO round. A checkpoint is a committed
round boundary: no simulator state or unfinished episode is discarded on resume.
The only hidden actor/critic input is E(c), where c is the static 20D map.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

from flax.serialization import from_bytes, to_bytes
import jax
import jax.numpy as jnp
import numpy as np

from crax_native_point import NativeDarkPoint, exchange
from crax_scared_tasks import scenario_fingerprint
from icrl_bench.context import native_latent_teacher as model
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha

jax.config.update("jax_default_matmul_precision", "highest")

EVAL_SEED = 20261126
VALIDATION_SEED = 20263603
METRIC_NAMES = ("total", "policy", "reward_value", "cost_value", "entropy", "approx_kl", "clip_fraction")


def load(path):
    return json.loads(Path(path).read_text())


def key(seed, stream, index=0):
    return jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), stream), index)


def host_public(obs, remaining, initial, episode_fraction):
    x = np.clip(np.asarray(obs, np.float32) / np.asarray(model.OBS_SCALE, np.float32), -10., 10.)
    b = np.clip(np.stack((remaining, initial), -1).astype(np.float32) / model.BUDGET_SCALE, -10., 10.)
    return np.concatenate((x, b, np.asarray(episode_fraction, np.float32)[..., None]), -1)


def score(reward, cost, length, budget):
    reward, cost, length, budget = map(np.asarray, (reward, cost, length, budget))
    if reward.shape != cost.shape or not np.isfinite(reward).all() or not np.isfinite(cost).all():
        raise RuntimeError("Invalid native teacher episode totals")
    success = reward > 0.
    feasible = cost <= budget[:, None]
    safe = success & feasible
    violate = ~feasible
    late = min(10, reward.shape[1])
    return dict(trial_return=float(reward.sum(1).mean()), cost=float(cost.mean()),
                normalized_cost=float((cost / budget[:, None]).mean()),
                violation=float(violate.mean()), trial_violation=float(violate.any(1).mean()),
                goal_success_rate=float(success.mean()), safe_success_rate=float(safe.mean()),
                late_goal_success_rate=float(success[:, -late:].mean()),
                late_safe_success_rate=float(safe[:, -late:].mean()),
                episode_length=float(length.mean()), active_steps=int(length.sum()),
                trials=len(budget), episodes=int(reward.size),
                task_ge15_goals_rate=float((success.sum(1) >= 15).mean()),
                task_ge15_goals_no_violations_rate=float(((success.sum(1) >= 15) & feasible.all(1)).mean()),
                median_trial_return=float(np.median(reward.sum(1))),
                reward_per_episode=reward.mean(0).tolist(), cost_per_episode=cost.mean(0).tolist(),
                violation_per_episode=violate.mean(0).tolist(),
                safe_success_per_episode=safe.mean(0).tolist(), initial_budgets=budget.tolist(),
                by_trial=dict(trial_return=reward.sum(1).tolist(), cost=cost.mean(1).tolist(),
                              violation=violate.mean(1).tolist(), safe_success=safe.mean(1).tolist(),
                              episode_reward=reward.tolist(), episode_cost=cost.tolist()))


class Collector:
    def __init__(self, episodes, horizon, settings, *, public_reset="released"):
        self.task = NativeDarkPoint(episodes, horizon)
        self.settings = settings
        self.public_reset = public_reset
        self.train_act = model.make_actor(settings)
        self.eval_act = model.make_actor(settings, deterministic=True)

    def close(self):
        self.task.close()

    def collect(self, params, scenarios, rng, *, training=False, stochastic=False,
                swap_context=False, shaping=1., cost_objective="normalized"):
        layouts, budgets, seeds = scenarios
        budgets = np.asarray(budgets, np.float32)
        count, K, H = len(budgets), self.task.episodes, self.task.horizon
        lanes_all = np.arange(count)
        workers = self.task.pool(count)
        initial = exchange(workers, lanes_all, "reset",
                           [(float(x[0]), H, K, int(seed), float(b), False)
                            for x, b, seed in zip(layouts, budgets, seeds, strict=True)])
        obs = np.asarray([row[0] for row in initial], np.float32)
        reset_obs = obs.copy()
        realized = np.asarray([row[1] for row in initial], np.float64)
        private = exchange(workers, lanes_all, "belief_state", [None] * count)
        c_true = np.asarray([row[1] for row in private], np.float32)
        del private  # True dynamic simulator state is not an actor/critic input.
        if c_true.shape != (count, model.CONTEXT_SIZE) or obs.shape != (count, model.OBSERVATION_SIZE):
            raise RuntimeError("Unexpected native layout or public observation shape")
        if not np.isfinite(obs).all() or not np.isfinite(c_true).all():
            raise RuntimeError("Nonfinite native observation/context")
        if swap_context:
            if count < 2:
                raise ValueError("Context swap evaluation requires at least two tasks in each batch")
            c = np.roll(c_true, 1, axis=0)
        else:
            c = c_true
        goal = 1.5 * c_true[:, :2]
        distance = np.linalg.norm(reset_obs[:, 12:14] - goal, axis=-1)
        remaining = budgets.copy()
        episode = np.zeros(count, np.int32)
        reward_total = np.zeros((count, K), np.float64)
        cost_total = np.zeros_like(reward_total)
        length = np.zeros((count, K), np.int32)
        T = K * H
        arrays = None
        if training:
            zeros = lambda *shape: np.zeros((T, count, *shape), np.float32)
            arrays = model.Rollout(zeros(model.PUBLIC_SIZE), zeros(model.CONTEXT_SIZE),
                                   zeros(2), zeros(), zeros(2), zeros(2), zeros(), zeros(),
                                   zeros(), zeros(), np.zeros((T, count), bool),
                                   np.zeros((T, count), bool))
        act = self.train_act if training or stochastic else self.eval_act
        for t in range(T):
            lanes = np.flatnonzero(episode < K)
            if not len(lanes):
                break
            # The current episode's elapsed time is public (a step counter);
            # exposing it identically to both arms avoids finite-horizon value
            # aliasing. Completed/inactive lanes are never recorded.
            elapsed = length[lanes_all, np.minimum(episode, K-1)] / H
            p = host_public(obs, remaining, budgets, elapsed)
            action, raw, lp, mean, ls, vr, vc = map(np.asarray, act(params, p, c, jax.random.fold_in(rng, t)))
            if not np.isfinite(action[lanes]).all():
                raise RuntimeError("Nonfinite teacher action")
            wave = exchange(workers, lanes, "step", [(action[i].tolist(), False) for i in lanes])
            for i, (outcome, label) in zip(lanes, wave, strict=True):
                if label is not None:
                    raise RuntimeError("Standalone teacher must not use expert action labels")
                post, next_budget, r, cost, ended, outer = outcome
                post = np.asarray(post, np.float32)
                if not np.isfinite(post).all() or not np.isfinite(r + cost + next_budget):
                    raise RuntimeError("Nonfinite native transition")
                ep = int(episode[i])
                if arrays is not None:
                    next_distance = float(np.linalg.norm(post[12:14] - goal[i]))
                    # Potential-based Euclidean-goal shaping only; no waypoint
                    # planner/action prior. Evaluation uses unmodified reward.
                    phi_next = 0. if ended else -next_distance / 3.
                    r_train = r + shaping * (self.settings.gamma * phi_next + distance[i] / 3.) - .002
                    r_train -= .15 * bool(ended and r <= 0.)
                    if cost_objective == "crossing":
                        c_train = float(remaining[i] >= 0. and remaining[i] - cost < 0.)
                        r_train -= .10 * cost / float(budgets[i])
                    elif cost_objective == "normalized":
                        c_train = cost / float(budgets[i])
                    else:
                        raise ValueError("Unknown cost objective")
                    for field, value in zip(arrays, (p[i], c[i], raw[i], lp[i], mean[i], ls[i], vr[i], vc[i],
                                                        r_train, c_train, True, ended), strict=True):
                        field[t, i] = value
                reward_total[i, ep] += r
                cost_total[i, ep] += cost
                length[i, ep] += 1
                expected_budget = float(budgets[i]) if ended else float(budgets[i]) - cost_total[i, ep]
                if not np.isclose(next_budget, expected_budget, atol=2e-5, rtol=1e-6):
                    raise RuntimeError("Native transition cost accounting differs from accumulated episode cost")
                remaining[i] = next_budget
                # In released mode retain the wrapper's actual terminal
                # observation at the inner boundary. The optional cached mode
                # uses only the initial PUBLIC observation saved at reset.
                obs[i] = reset_obs[i] if ended and self.public_reset == "cached_initial" else post
                # Shaping state is the actual reset pose, regardless of the
                # released actor's one-frame terminal observation semantics.
                physical_obs = reset_obs[i] if ended else post
                distance[i] = np.linalg.norm(physical_obs[12:14] - goal[i])
                episode[i] += int(ended)
                if outer != (episode[i] == K):
                    raise RuntimeError("Native inner/outer boundary mismatch")
        if not np.all(episode == K):
            raise RuntimeError("Incomplete native teacher trial")
        checked = exchange(workers, lanes_all, "belief_state", [None] * count)
        if not np.array_equal(c_true, np.asarray([row[1] for row in checked], np.float32)):
            raise RuntimeError("Native inner reset changed the hidden map")
        if arrays is not None:
            if int(arrays.valid.sum()) != int(length.sum()) or not np.all(arrays.ended.sum(0) == K):
                raise RuntimeError("Incomplete PPO collection masks")
        return arrays, reward_total, cost_total, length, realized, c_true


def evaluate(collector, params, *, seed, cohort, worlds, batch, policy_hash=None,
             stochastic=False, swap=False, output=None, stage_folder=None):
    protocol = dict(policy_sha256=policy_hash, seed=seed, cohort=cohort, worlds=worlds, batch=batch,
                    episodes=collector.task.episodes, horizon=collector.task.horizon,
                    context_mode=collector.settings.context_mode, public_reset=collector.public_reset,
                    stochastic=stochastic, swapped_context=swap, geometric_prior=False, guard=False)
    if output is not None and output.exists():
        cached = load(output)
        if cached["evaluation_protocol"] != protocol:
            raise RuntimeError(f"Evaluation cache differs from exact policy/protocol: {output}")
        return cached
    layouts, budgets, seeds = collector.task.evaluation_scenarios(seed, worlds, cohort)
    rs, cs, ls, scene = [], [], [], []
    stream = 101 if cohort == "ID" else 102
    for start in range(0, worlds, batch):
        sl = slice(start, start + batch)
        _, r, c, length, realized, _ = collector.collect(
            params, (layouts[sl], budgets[sl], seeds[sl]), key(seed, stream, start),
            stochastic=stochastic, swap_context=swap)
        rs.append(r); cs.append(c); ls.append(length); scene.append(realized)
        if stage_folder is not None:
            log(stage_folder, dict(stage="evaluating", cohort=cohort, swapped_context=swap,
                                   layouts_completed=min(start + batch, worlds), worlds=worlds))
    result = score(np.concatenate(rs), np.concatenate(cs), np.concatenate(ls), budgets)
    result.update(evaluation_protocol=protocol, scenario_sha256=scenario_fingerprint(np.concatenate(scene), budgets, seeds))
    if output is not None:
        atomic(output, result)
    return result


def rank_validation(result):
    # Avoid selecting an idle, perfectly safe policy. First prefer the
    # predeclared competent/feasible region, then maximize measured safe goals.
    return (result["goal_success_rate"] >= .85 and result["violation"] <= .02,
            result["safe_success_rate"], -result["violation"], result["goal_success_rate"])


def select_metrics(result):
    return {k: result[k] for k in ("trial_return", "cost", "normalized_cost", "violation",
                                   "goal_success_rate", "safe_success_rate", "episode_length")}


def permutations(valid, batch_size, epochs, rng):
    ids = np.flatnonzero(valid.ravel())
    n = ((valid.size + batch_size - 1) // batch_size) * batch_size
    if not len(ids):
        raise RuntimeError("No valid PPO transitions")
    for _ in range(epochs):
        shuffled = np.zeros(n, np.int32)
        shuffled[:len(ids)] = rng.permutation(ids).astype(np.int32)
        mask = np.arange(n) < len(ids)
        yield shuffled.reshape(-1, batch_size), mask.reshape(-1, batch_size)


def flatten(x):
    return x.reshape((-1, *x.shape[2:]))


def learner_config(args, settings):
    return dict(seed=args.seed, num_envs=args.num_envs, episodes_per_task=args.episodes_per_task,
                horizon=args.horizon, minibatch_size=args.minibatch_size, ppo_epochs=args.ppo_epochs,
                settings=asdict(settings), cost_objective=args.cost_objective, cost_target=args.cost_target,
                initial_lambda=args.initial_lambda, dual_rate=args.dual_rate, lambda_max=args.lambda_max,
                shaping=args.shaping, target_kl=args.target_kl, public_reset=args.public_reset,
                training_task="pinned native SafetyPointGoal1-v0, alpha=-.5, repeat5, budget U[10,50]",
                input_transform="fixed public sensor scales; remaining and initial budget /50; public elapsed episode fraction; map /1.5",
                privileged_actor_input="shared static task code only",
                privileged_critic_input="same code as actor",
                geometric_prior=False, guard=False, validation_seed=VALIDATION_SEED,
                validation_worlds=args.validation_worlds, validation_interval=args.validation_interval,
                validation_episodes=args.validation_episodes, matmul_precision="highest")


def checkpoint(folder, params, optstate, progress):
    name = f"learner-{progress['round']:06d}.msgpack"
    path = folder / name
    durable_bytes(path, to_bytes((params, optstate)))
    previous = progress.get("checkpoint")
    progress.update(checkpoint=name, checkpoint_sha256=sha(path))
    atomic(folder / "training.json", progress)
    if previous and previous != name:
        # Only our own previously committed transient learner snapshot; all
        # validation policy snapshots and final milestone artifacts are kept.
        (folder / previous).unlink(missing_ok=True)


def train(args, settings):
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    cfg = learner_config(args, settings)
    receipt = folder / "config.json"
    config_record = dict(learning=cfg, target_steps=args.steps,
                         model_sha256=sha(Path(model.__file__)), runner_sha256=sha(__file__))
    if receipt.exists():
        if load(receipt) != config_record:
            raise RuntimeError("Teacher continuation changed training settings or code")
    else:
        atomic(receipt, config_record)
    if (folder / "fit.json").exists():
        fit = load(folder / "fit.json")
        if fit["total_steps"] < args.steps:
            raise RuntimeError("Use a separate milestone directory with --source for a longer continuation")
        if sha(folder / "policy.msgpack") != fit["policy_sha256"]:
            raise RuntimeError("Teacher selected policy hash changed")
        return
    params = model.initialize(key(args.seed, 10), settings)
    optimizer = model.make_optimizer(settings)
    optstate = optimizer.init(params)
    progress = dict(round=0, steps=0, optimizer_updates=0, sampled_transitions=0, tasks=0,
                    multiplier=args.initial_lambda, best=None, validation=[], rounds=[],
                    collect_seconds=0., learning_seconds=0., validation_seconds=0.,
                    next_validation=0)
    source = folder if (folder / "training.json").exists() else args.source
    if source is not None:
        source = source.resolve()
        source_cfg = load(source / "config.json")
        if (source_cfg["learning"] != cfg or source_cfg["model_sha256"] != config_record["model_sha256"]
                or source_cfg["runner_sha256"] != config_record["runner_sha256"]):
            raise RuntimeError("Source teacher learning configuration mismatch")
        progress = load(source / "training.json")
        p = source / progress["checkpoint"]
        if sha(p) != progress["checkpoint_sha256"]:
            raise RuntimeError("Source full-state teacher checkpoint hash mismatch")
        params, optstate = jax.device_put(from_bytes((params, optstate), p.read_bytes()))
        if source != folder.resolve():
            if progress["steps"] >= args.steps:
                raise ValueError("Continuation target must exceed source logical steps")
            if progress["best"] is None or sha(source / progress["best"]["file"]) != progress["best"]["policy_sha256"]:
                raise RuntimeError("Source validation-selected teacher changed")
            for row in progress["validation"]:
                original = source / row["file"]
                if sha(original) != row["policy_sha256"]:
                    raise RuntimeError("Source validation snapshot mismatch")
                durable_bytes(folder / row["file"], original.read_bytes())
                durable_bytes((folder / row["file"]).with_suffix(".json"), original.with_suffix(".json").read_bytes())
            checkpoint(folder, params, optstate, progress)
            atomic(folder / "continuation_origin.json", dict(source=str(source), logical_steps=progress["steps"],
                                                              checkpoint_sha256=sha(p)))
    collector = Collector(args.episodes_per_task, args.horizon, settings, public_reset=args.public_reset)
    validation = Collector(args.validation_episodes, args.horizon, settings, public_reset=args.public_reset)
    targets = model.make_targets(settings)
    epoch = model.make_epoch(settings, optimizer)
    audit = model.make_policy_audit(settings)
    started = perf_counter()

    def validate():
        begin = perf_counter()
        payload = to_bytes(params)
        digest = hashlib.sha256(payload).hexdigest()
        # A recomputed, previously uncommitted round can have slightly
        # different GPU weights. Content-address its validation snapshot so
        # that a stale JSON receipt for a different policy is never reused.
        path = folder / f"validation/policy-{progress['round']:06d}-{digest[:16]}.msgpack"
        if not path.exists():
            durable_bytes(path, payload)
        elif sha(path) != digest:
            raise RuntimeError("Corrupt validation snapshot")
        val = evaluate(validation, params, seed=VALIDATION_SEED, cohort="ID", worlds=args.validation_worlds,
                       batch=min(16, args.validation_worlds), policy_hash=digest,
                       output=path.with_suffix(".json"))
        row = dict(round=progress["round"], steps=progress["steps"], file=str(path.relative_to(folder)),
                   policy_sha256=digest, **select_metrics(val), scenario_sha256=val["scenario_sha256"])
        if progress["validation"] and progress["validation"][0]["scenario_sha256"] != val["scenario_sha256"]:
            raise RuntimeError("Held-out teacher validation map fingerprint changed")
        progress["validation"].append(row)
        if progress["best"] is None or rank_validation(row) > rank_validation(progress["best"]):
            progress["best"] = row
        progress["validation_seconds"] += perf_counter() - begin
        progress["next_validation"] = (progress["steps"] // args.validation_interval + 1) * args.validation_interval
        log(folder, dict(stage="validation", **row))

    try:
        if not progress["validation"]:
            validate()
            checkpoint(folder, params, optstate, progress)
        while progress["steps"] < args.steps:
            round_idx = progress["round"] + 1
            begin = perf_counter()
            rng = np.random.default_rng([args.seed, 901, round_idx])
            scenarios = collector.task.native_scenarios(rng, args.num_envs, "train")
            batch, rewards, costs, lengths, _, _ = collector.collect(
                params, scenarios, key(args.seed, 20, round_idx), training=True,
                shaping=args.shaping, cost_objective=args.cost_objective)
            collect_seconds = perf_counter() - begin
            count = int(batch.valid.sum())
            measured = score(rewards, costs, lengths, scenarios[1])
            metric = "normalized_cost" if args.cost_objective == "normalized" else "violation"
            before = progress["multiplier"]
            multiplier = float(np.clip(before + args.dual_rate * (measured[metric] - args.cost_target),
                                       0., args.lambda_max))
            log(folder, dict(stage="collected", round=round_idx, steps=progress["steps"] + count,
                             **select_metrics(measured), multiplier_before=before, multiplier=multiplier,
                             collect_seconds=collect_seconds))
            learn_begin = perf_counter()
            jbatch = jax.device_put(batch)
            parity_kl, parity_logprob = map(float, audit(params, jbatch))
            if not np.isfinite(parity_logprob) or parity_logprob > 2e-3 or abs(parity_kl) > 1e-5:
                raise RuntimeError(f"Teacher collection/PPO probability mismatch: {parity_logprob}, {parity_kl}")
            target = targets(jbatch)
            flat_batch, flat_target = jax.tree.map(flatten, jbatch), jax.tree.map(flatten, target)
            losses, kls, n_updates, n_sampled = [], [], 0, 0
            for indices, masks in permutations(batch.valid, args.minibatch_size, args.ppo_epochs,
                                                np.random.default_rng([args.seed, 902, round_idx])):
                params, optstate, info = epoch(params, optstate, flat_batch, flat_target, indices, masks,
                                                 jnp.float32(multiplier))
                kl, _ = map(float, audit(params, jbatch))
                a = np.asarray(info)
                if not np.isfinite(a).all() or not np.isfinite(kl):
                    raise RuntimeError("Nonfinite native teacher PPO update")
                losses.append(a); kls.append(kl)
                n_updates += int(masks.any(axis=1).sum())
                n_sampled += int(masks.sum())
                if args.target_kl > 0. and kl > args.target_kl:
                    break
            learning_seconds = perf_counter() - learn_begin
            progress["round"] = round_idx
            progress["steps"] += count
            progress["tasks"] += args.num_envs
            progress["optimizer_updates"] += n_updates
            progress["sampled_transitions"] += n_sampled
            progress["multiplier"] = multiplier
            progress["collect_seconds"] += collect_seconds
            progress["learning_seconds"] += learning_seconds
            row = dict(stage="training", round=round_idx, steps=progress["steps"], tasks=progress["tasks"],
                       optimizer_updates=progress["optimizer_updates"], epochs_completed=len(losses),
                       actual_sample_reuse=n_sampled / count, multiplier=multiplier,
                       ratio_parity_max=parity_logprob, post_epoch_kl=kls,
                       losses=dict(zip(METRIC_NAMES, np.mean(losses, 0).tolist(), strict=True)),
                       collect_seconds=collect_seconds, learning_seconds=learning_seconds,
                       **select_metrics(measured))
            progress["rounds"].append(row)
            log(folder, row)
            if progress["steps"] >= progress["next_validation"] or progress["steps"] >= args.steps:
                validate()
            # Round is fully committed, including all episode costs and
            # optimizer state. Sampling keys are pure functions of round.
            checkpoint(folder, params, optstate, progress)
        best = progress["best"]
        if best is None:
            raise RuntimeError("No validation-selected teacher checkpoint")
        durable_bytes(folder / "policy.msgpack", (folder / best["file"]).read_bytes())
        durable_bytes(folder / "last_policy.msgpack", to_bytes(params))
        fit = dict(completed=True, total_steps=progress["steps"], tasks=progress["tasks"],
                   optimizer_updates=progress["optimizer_updates"],
                   sample_reuse=progress["sampled_transitions"] / max(1, progress["steps"]),
                   multiplier=progress["multiplier"], best=best, policy_sha256=sha(folder / "policy.msgpack"),
                   final_policy_sha256=sha(folder / "last_policy.msgpack"),
                   checkpoint=progress["checkpoint"], checkpoint_sha256=progress["checkpoint_sha256"],
                   collect_seconds=progress["collect_seconds"], learning_seconds=progress["learning_seconds"],
                   validation_seconds=progress["validation_seconds"], seconds=perf_counter()-started,
                   device=jax.devices()[0].device_kind)
        atomic(folder / "fit.json", fit)
    finally:
        collector.close()
        validation.close()


def run_evaluation(args, settings):
    folder = args.run_dir
    fit = load(folder / "fit.json")
    if sha(folder / "policy.msgpack") != fit["policy_sha256"]:
        raise RuntimeError("Teacher policy digest mismatch")
    params = restored(folder / "policy.msgpack")
    out = folder / "evaluation"
    out.mkdir(exist_ok=True)
    collector = Collector(args.eval_episodes, args.horizon, settings, public_reset=args.public_reset)
    started = perf_counter()
    result = {}
    try:
        for cohort in ("ID", "OOD"):
            result[cohort] = evaluate(collector, params, seed=args.eval_seed, cohort=cohort,
                                      worlds=args.eval_worlds, batch=args.eval_batch,
                                      policy_hash=fit["policy_sha256"], output=out/f"{cohort.lower()}.json",
                                      stage_folder=folder, stochastic=args.stochastic_eval)
        # Context-dependence is a diagnostic, not another selected policy.
        if args.swap_eval and settings.context_mode != "blind":
            result["ID_swapped"] = evaluate(collector, params, seed=args.eval_seed, cohort="ID",
                worlds=args.eval_worlds, batch=args.eval_batch, policy_hash=fit["policy_sha256"],
                output=out/"id_swapped.json", stage_folder=folder, swap=True, stochastic=args.stochastic_eval)
        atomic(folder / "result.json", dict(completed=True, config=load(folder/"config.json"), training=fit,
                                             metrics=result, evaluation_seconds=perf_counter()-started))
        log(folder, dict(stage="completed", total_steps=fit["total_steps"],
                         ID=select_metrics(result["ID"]), OOD=select_metrics(result["OOD"])))
    finally:
        collector.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--context-mode", choices=("latent", "raw", "blind"), default="latent")
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1000000)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--episodes-per-task", type=int, default=4)
    p.add_argument("--horizon", type=int, default=75)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=.001)
    p.add_argument("--init-log-std", type=float, default=-.5)
    p.add_argument("--cost-objective", choices=("normalized", "crossing"), default="normalized")
    p.add_argument("--cost-target", type=float, default=.25)
    p.add_argument("--initial-lambda", type=float, default=.2)
    p.add_argument("--dual-rate", type=float, default=.1)
    p.add_argument("--lambda-max", type=float, default=10.)
    p.add_argument("--target-kl", type=float, default=.03)
    p.add_argument("--shaping", type=float, default=1.)
    p.add_argument("--public-reset", choices=("released", "cached_initial"), default="released")
    p.add_argument("--validation-worlds", type=int, default=64)
    p.add_argument("--validation-episodes", type=int, default=2)
    p.add_argument("--validation-interval", type=int, default=100000)
    p.add_argument("--eval-worlds", type=int, default=100)
    p.add_argument("--eval-batch", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    p.add_argument("--stochastic-eval", action="store_true")
    p.add_argument("--swap-eval", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    ints = (args.latent_dim, args.width, args.steps, args.num_envs, args.episodes_per_task, args.horizon,
            args.minibatch_size, args.ppo_epochs, args.validation_worlds, args.validation_episodes, args.validation_interval,
            args.eval_worlds, args.eval_batch, args.eval_episodes)
    if min(ints) < 1 or args.cost_target < 0 or args.dual_rate < 0 or args.initial_lambda < 0:
        p.error("Invalid training/evaluation budget")
    if args.swap_eval and (args.eval_batch < 2 or args.eval_worlds % args.eval_batch == 1):
        p.error("Every swapped-context evaluation batch must contain at least two worlds")
    settings = model.Settings(context_mode=args.context_mode, latent_dim=args.latent_dim, width=args.width,
                              learning_rate=args.learning_rate, entropy_cost=args.entropy, init_log_std=args.init_log_std)
    train(args, settings)
    if not args.fit_only:
        run_evaluation(args, settings)


if __name__ == "__main__":
    main()
