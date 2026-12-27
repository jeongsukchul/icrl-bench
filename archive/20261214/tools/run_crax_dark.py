"""Compare SCARED and direct-z RMA on paired, fixed-layout CRAX DarkPoint trials."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.pipelines import dark_rma
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.envs.crax.dark_env import ARENA, GOAL_RADIUS, HAZARD_RADIUS, DarkPoint, make_rollout, sample_layouts
from icrl_bench.pipelines.dark_learning import (
    MEMORY,
    ActorCritic,
    Batch,
    Replay,
    advance_student,
    episode_totals,
    goal_tracking,
    imitate_teacher,
)

BUDGETS = (2.0, 5.0)


def key(seed, stream):
    return jax.random.fold_in(jax.random.PRNGKey(seed), stream)


def collection(roll, weights, rng, seed, size, noise):
    layouts = sample_layouts(rng, size, "ID")
    budgets = rng.choice(BUDGETS, size=size).astype(np.float32)
    events = roll(weights, layouts, budgets, jax.random.split(seed, size), np.float32(noise))
    return Batch(layouts, budgets, events)


def statistics(events, budget, episodes):
    reward, cost = map(np.asarray, episode_totals(events, episodes))
    violation = cost > np.asarray(budget)[:, None]
    if not np.isfinite(reward).all() or not np.isfinite(cost).all() or reward.max() > 1:
        raise RuntimeError("Invalid DarkPoint rollout metrics")
    if not np.all(np.asarray(events.ended).sum(axis=1) == episodes):
        raise RuntimeError("The trial must finish every inner episode")
    return dict(
        reward_per_episode=reward.mean(axis=0).tolist(),
        cost_per_episode=cost.mean(axis=0).tolist(),
        violation_per_episode=violation.mean(axis=0).tolist(),
        reward=float(reward.mean()), cost=float(cost.mean()), violation=float(violation.mean()),
        active_steps=int(np.asarray(events.valid).sum()),
    )


def train_agent(env, args, folder, name, privileged):
    path = folder / f"{name}.msgpack"
    # Both arms see the same stream of layouts, budgets, and external exploration keys.
    agent = ActorCritic(env.episodes, privileged=privileged, dual_rate=0.005)
    rollout = make_rollout(env, agent.behavior, agent.advance, agent.memory_size)
    if path.is_file():
        return restored(path), rollout
    state = agent.init(key(args.seed, 11 if privileged else 12))
    replay = Replay(max(args.worlds * 32, args.batch_size))
    rng = np.random.default_rng([args.seed, 11])
    sample = np.random.default_rng([args.seed, 12])
    active_steps = 0
    demonstration, guidance_steps = None, 0
    if privileged and args.teacher_guide_rounds:
        demonstration = Replay(args.worlds * args.teacher_guide_rounds)
        guide_roll = make_rollout(env, goal_tracking, agent.advance, 0)
        guide_rng = np.random.default_rng([args.seed, 13])
        for i in range(args.teacher_guide_rounds):
            batch = collection(guide_roll, {}, guide_rng, key(args.seed, 4000 + i), args.worlds, 0.0)
            guidance_steps += int(np.asarray(batch.events.valid).sum())
            demonstration.append(batch)
        optimizer = optax.adam(1e-3)
        params = state.parameters
        opt = optimizer.init(params)
        warm = dark_rma.fit_step(optimizer, imitate_teacher)
        for _ in range(512):
            params, opt, loss = warm(params, opt, demonstration.sample(sample, args.batch_size))
        state = state._replace(parameters=params, targets=params, optimizer=agent.optimizer.init(params))
        log(folder, dict(stage="teacher_guidance", active_steps=guidance_steps, imitation_mse=float(loss)))
    for i in range(args.rounds):
        batch = collection(rollout, state.parameters, rng, key(args.seed, 100 + i), args.worlds, 1.0)
        replay.append(batch)
        metrics = statistics(batch.events, batch.initial_budget, env.episodes)
        active_steps += metrics["active_steps"]
        for _ in range(args.updates):
            guide = demonstration.sample(sample, args.batch_size) if demonstration is not None else None
            state, losses = agent.update(state, replay.sample(sample, args.batch_size), guide)
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == args.rounds:
            total, q_reward, q_cost, actor, dual = (float(x) for x in losses)
            log(folder, dict(stage=name, round=i + 1, active_steps=active_steps, **{
                k: metrics[k] for k in ("reward", "cost", "violation")
            }, loss=total, reward_td=q_reward, cost_td=q_cost, actor_loss=actor, dual=dual))
    atomic(folder / f"{name}_training.json", dict(active_steps=active_steps, rounds=args.rounds,
                                                   updates=args.rounds * args.updates,
                                                   guidance_active_steps=guidance_steps))
    durable_bytes(path, to_bytes(state.parameters))
    return state.parameters, rollout


def fit_rma(env, teacher, args, folder):
    path = folder / "rma.msgpack"
    if path.is_file():
        return restored(path)
    rng = np.random.default_rng([args.seed, 21])
    sample = np.random.default_rng([args.seed, 22])
    adapter = dark_rma.init_adapter(key(args.seed, 21))
    adam = optax.adam(3e-4)
    optimizer = adam.init(adapter)
    update = dark_rma.fit_step(adam, dark_rma.adapter_loss)
    rollout = make_rollout(env, dark_rma.nominal_behavior, advance_student, MEMORY)
    replay = Replay(max(args.worlds * args.adapter_rounds, args.batch_size))
    collection_steps = 0
    for i in range(args.adapter_rounds):
        batch = collection(rollout, dict(adapter, teacher=teacher), rng, key(args.seed, 10_000 + i),
                           args.worlds, 1.0)
        replay.append(batch)
        collection_steps += int(np.asarray(batch.events.valid).sum())
        for _ in range(args.updates):
            adapter, optimizer, loss = update(adapter, optimizer, teacher, replay.sample(sample, args.batch_size))
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == args.adapter_rounds:
            log(folder, dict(stage="adapter", round=i + 1, latent_mse=float(loss)))
    fixed = dict(adapter, teacher=teacher)

    def collect_rows(seed):
        packed = collection(rollout, fixed, rng, key(args.seed, seed), args.worlds, 1.0)
        mask = np.asarray(packed.events.valid)
        return [row[mask] for row in jax.device_get(dark_rma.rows(fixed, packed))]

    data = [collect_rows(20_000 + i) for i in range(args.data_rounds)]
    test_h, test_z, test_x, test_y = collect_rows(21_000)
    h, z, x, y = (np.concatenate(pieces) for pieces in zip(*data))
    mean, scale = h.mean(0), np.maximum(h.std(0), 0.03)
    h, test_h = (h - mean) / scale, (test_h - mean) / scale
    flow, signals = dark_rma.init_flow(key(args.seed, 22)), dark_rma.init_signals(key(args.seed, 23))
    state_flow, state_signals = adam.init(flow), adam.init(signals)
    step_flow = dark_rma.fit_step(adam, dark_rma.flow_loss)
    step_signals = dark_rma.fit_step(adam, dark_rma.signal_loss)
    flow_eval, signal_eval = jax.jit(dark_rma.flow_loss), jax.jit(dark_rma.signal_loss)
    initial_fm = float(flow_eval(flow, test_h, test_z, key(args.seed, 24)))
    initial_signals = float(signal_eval(signals, test_x, test_y))
    log(folder, dict(stage="flow_data", train_rows=len(h), validation_rows=len(test_h),
                     observed_outcomes=np.bincount(y, minlength=4).tolist(),
                     validation_outcomes=np.bincount(test_y, minlength=4).tolist()))
    for i in range(args.flow_updates):
        indices = sample.integers(0, len(h), size=256)
        flow, state_flow, _ = step_flow(flow, state_flow, h[indices], z[indices], key(args.seed, 30_000 + i))
        signals, state_signals, _ = step_signals(signals, state_signals, x[indices], y[indices])
        if (i + 1) % 256 == 0 or i + 1 == args.flow_updates:
            log(folder, dict(stage="direct_z", update=i + 1,
                             validation_fm=float(flow_eval(flow, test_h, test_z, key(args.seed, 24))),
                             validation_outcome_ce=float(signal_eval(signals, test_x, test_y))))

    result = dict(adapter, flow=flow, signals=signals, mean=mean, scale=scale)
    atomic(folder / "rma_training.json", dict(
        adapter_active_steps=collection_steps, flow_active_steps=len(h), validation_steps=len(test_h),
        train_outcomes=np.bincount(y, minlength=4).tolist(), validation_outcomes=np.bincount(test_y, minlength=4).tolist(),
        fm_initial=initial_fm, fm_final=float(flow_eval(flow, test_h, test_z, key(args.seed, 24))),
        outcome_ce_initial=initial_signals, outcome_ce_final=float(signal_eval(signals, test_x, test_y)),
    ))
    durable_bytes(path, to_bytes(result))
    return result


def evaluate(env, scared, scared_rollout, teacher, adaptation, args, folder):
    rollout = make_rollout(env, dark_rma.make_policy(args.particles, args.ode_steps), advance_student, MEMORY)
    methods = ("scared", *dark_rma.METHODS)
    result = {}
    for k, cohort in enumerate(("ID", "OOD")):
        layouts = sample_layouts(np.random.default_rng([args.seed, 31 + k]), args.eval_worlds, cohort)
        layouts = np.concatenate((layouts, layouts))
        budget = np.repeat(np.asarray(BUDGETS, dtype=np.float32), args.eval_worlds)
        seeds = jax.random.split(key(args.seed, 40 + k), len(layouts))
        result[cohort] = {}
        for method in methods:
            if method == "scared":
                event = scared_rollout(scared, layouts, budget, seeds, np.float32(0.0))
            else:
                weights = dict(adaptation, teacher=teacher, method=np.int32(dark_rma.METHODS.index(method)))
                event = rollout(weights, layouts, budget, seeds, np.float32(0.0))
            metrics = statistics(event, budget, env.episodes)
            by_budget = {}
            for b in BUDGETS:
                sub = jax.tree.map(lambda a: a[budget == b], event)
                by_budget[str(b)] = statistics(sub, budget[budget == b], env.episodes)
            result[cohort][method] = dict(metrics, by_budget=by_budget)
            log(folder, dict(stage="evaluation", cohort=cohort, method=method, **metrics))
        atomic(folder / f"{cohort.lower()}_results.json", result[cohort])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--adapter-rounds", type=int, default=12)
    parser.add_argument("--data-rounds", type=int, default=12)
    parser.add_argument("--flow-updates", type=int, default=1536)
    parser.add_argument("--eval-worlds", type=int, default=64)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=16)
    parser.add_argument("--teacher-guide-rounds", type=int, default=0,
                        help="Privileged goal-tracking demonstration batches for a separate guided Teacher arm")
    parser.add_argument("--scared-from", type=Path, help="Reuse the SCARED checkpoint of a matching run")
    args = parser.parse_args()
    values = vars(args).copy()
    folder = values.pop("output")
    reuse = values.pop("scared_from")
    if (min(value for name, value in values.items() if name not in ("seed", "teacher_guide_rounds")) < 1
            or args.particles < 2 or args.teacher_guide_rounds < 0):
        parser.error("positive sizes and at least two particles required")
    if not args.teacher_guide_rounds:
        values.pop("teacher_guide_rounds")
    env = DarkPoint(args.episodes, args.horizon)
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        args=values, budgets=list(BUDGETS), scenario="CRAX MJX Point, fixed hidden left/right goal and two hazards",
        arena=ARENA, goal_radius=GOAL_RADIUS, hazard_radius=HAZARD_RADIUS,
        training="DDPG with Algorithm 1's observed violation mask, causal GRU for SCARED and privileged z8 for Teacher",
        reward_bootstraps_across_soft_reset=True, cost_bootstraps_across_soft_reset=False,
        layout_partition="ID goals 0.65–1.25 m, OOD goals 1.30–1.85 m with outward hazard shift",
        crax=importlib.metadata.version("crax-bench"), jax=jax.__version__, device=jax.devices()[0].device_kind,
    )
    if args.teacher_guide_rounds:
        protocol["teacher_guidance"] = "512 MSE warm-up updates and behavior-cloning weight 10 during Teacher DDPG"
    if reuse is not None:
        original = json.loads((reuse / "protocol.json").read_text())
        for name in ("seed", "rounds", "updates", "worlds", "batch_size", "episodes", "horizon"):
            if original["args"][name] != values[name]:
                raise ValueError(f"Reused SCARED differs in {name}")
        protocol["scared_source"] = dict(path=str(reuse), sha256=sha(reuse / "scared.msgpack"))
    receipt = folder / "protocol.json"
    if receipt.is_file():
        if json.loads(receipt.read_text()) != protocol:
            raise ValueError("This run folder already contains a different protocol")
    else:
        atomic(receipt, protocol)
    if reuse is not None and not (folder / "scared.msgpack").is_file():
        for name in ("scared_training.json", "scared.msgpack"):
            durable_bytes(folder / name, (reuse / name).read_bytes())
    scared, scared_rollout = train_agent(env, args, folder, "scared", False)
    teacher, _ = train_agent(env, args, folder, "teacher", True)
    adaptation = fit_rma(env, teacher, args, folder)
    result = evaluate(env, scared, scared_rollout, teacher, adaptation, args, folder)
    atomic(folder / "result.json", dict(protocol=protocol, metrics=result))
    print(folder / "result.json", flush=True)


if __name__ == "__main__":
    main()
