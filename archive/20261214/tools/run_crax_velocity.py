"""Train and compare safe in-context agents on CRAX HalfCheetah or Ant."""

import argparse
import importlib.metadata
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.envs.crax.dark_env import State, make_rollout
from icrl_bench.envs.crax.velocity_trial import (
    BASE_LIMITS,
    ID_LIMITS,
    INTERVAL_PRIOR,
    OOD_RANGE,
    PAPER_TRAIN_LIMITS,
    PAPER_UNSEEN_ID,
    TRAIN_RANGES,
    VelocityTrial,
    encode_limit,
    locomotion_exploration,
    update_interval,
)
from icrl_bench.evaluation.velocity import BUDGETS, metrics, scenarios
from icrl_bench.flow.adjoint import AdjointConfig
from icrl_bench.pipelines import dark_rma
from icrl_bench.pipelines.dark_learning import (
    LATENT,
    MEMORY,
    VALUE,
    ActorCritic,
    Batch,
    Replay,
    advance_student,
    features,
    nominal_context,
    value,
)

METHODS = ("oracle", "fixed_prior", "rma", "interval_mid", "interval_sample", "fm1", "fm8_q", "interval8_q")


def key(seed, stream):
    return jax.random.fold_in(jax.random.PRNGKey(seed), stream)


def agent_for(env, args, privileged):
    return ActorCritic(env.episodes, privileged=privileged, learning_rate=args.learning_rate,
                       dual_rate=args.dual_rate, observation_size=env.observation_size,
                       action_size=env.action_size, context_size=1, encode_world=encode_limit,
                       exploration=locomotion_exploration, cost_scale=args.cost_scale)


def train(env, args, folder, label, agent):
    rollout = make_rollout(env, agent.behavior, agent.advance, agent.memory_size)
    checkpoint = folder / f"{label}.msgpack"
    if checkpoint.is_file():
        return restored(checkpoint), rollout
    state = agent.init(key(args.seed, 11 if agent.privileged else 12))
    replay = Replay(max(args.worlds * 32, args.batch_size))
    train_rng = np.random.default_rng([args.seed, 11])
    replay_rng = np.random.default_rng([args.seed, 12])
    validation = scenarios(np.random.default_rng([args.seed, 50]), args.worlds, "train", key(args.seed, 60))
    best = None
    steps = 0

    for i in range(args.rounds):
        limits, budgets, seeds = scenarios(train_rng, args.worlds, "train", key(args.seed, 100 + i))
        strength = np.float32(i >= args.warmup_rounds)
        noise = np.float32(1.0 - 0.75 * i / max(args.rounds - 1, 1))
        events = jax.device_get(rollout(state.parameters, limits, budgets, seeds, noise))
        replay.append(Batch(limits, budgets, events))
        steps += int(events.valid.sum())
        for _ in range(args.updates):
            state, losses = agent.update(state, replay.sample(replay_rng, args.batch_size), None, strength)
        if i == 0 or (i + 1) % 12 == 0 or i + 1 == args.rounds:
            train_metrics = metrics(env, events, budgets)
            valid_events = rollout(state.parameters, *validation, np.float32(0.0))
            val = metrics(env, valid_events, validation[1])
            score = val["reward"] - 5.0 * val["excess"]
            if best is None or score > best[0]:
                best = score, state.parameters, i + 1, val
            losses = list(map(float, losses))
            log(folder, dict(stage=label, round=i + 1, active_steps=steps, noise=float(noise),
                             lagrange=losses[-1], losses=losses[:-1], train=train_metrics,
                             validation=val, validation_score=score, best_round=best[2]))
    _, parameters, selected_round, val = best
    atomic(folder / f"{label}_training.json", dict(active_steps=steps, selected_round=selected_round,
                                                   rounds=args.rounds, validation=val))
    durable_bytes(checkpoint, to_bytes(parameters))
    return parameters, rollout


def train_ppo_teacher(env, args, folder):
    from icrl_bench.learners.ppo.velocity_ppo import PpoVelocityTeacher, train_policy

    agent = PpoVelocityTeacher(env, args.cost_scale)
    checkpoint = folder / "teacher.msgpack"
    if checkpoint.is_file():
        return restored(checkpoint), agent
    motor_checkpoint = folder / "ppo_policy.msgpack"
    if motor_checkpoint.is_file():
        policy = restored(motor_checkpoint)
    else:
        policy, training = train_policy(env, args, BUDGETS, folder, key(args.seed, 79))
        atomic(folder / "ppo_policy_training.json", training)
        durable_bytes(motor_checkpoint, to_bytes(policy))

    rollout = make_rollout(env, agent.behavior, agent.advance, agent.memory_size)
    rng = np.random.default_rng([args.seed, 80])

    @jax.jit
    def targets(events):
        def backward(carry, row):
            episode_reward, episode_cost = carry
            r, c, ended, finished = row
            returns = r + 0.99 * (~finished) * episode_reward, args.cost_scale * c + (~ended) * episode_cost
            return returns, returns

        steps = tuple(x.T for x in (events.reward, events.cost, events.ended, events.trial_done))
        zeros = jnp.zeros(events.reward.shape[0])
        _, (reward, cost) = jax.lax.scan(backward, (zeros, zeros), steps, reverse=True)
        return reward.T, cost.T

    def collect(stream):
        limits, budgets, seeds = scenarios(rng, args.worlds, "train", key(args.seed, stream))
        events = rollout(policy, limits, budgets, seeds, np.float32(0.35))
        reward, cost = targets(events)
        z = encode_limit(policy["history"], limits)
        z = jnp.broadcast_to(z[:, None], (*events.observation.shape[:2], LATENT))
        x = features(events.observation, events.budget, z)
        mask = np.asarray(events.valid)
        return tuple(np.asarray(a)[mask] for a in (x, events.action, reward, cost))

    samples = [collect(40_000 + i) for i in range(args.flow_rounds)]
    validation = collect(41_000)
    dataset = tuple(np.concatenate(rows) for rows in zip(*samples))
    width = dataset[0].shape[-1] + env.action_size
    critics = {name: VALUE.init(key(args.seed, 85 + i), jnp.zeros(width))
               for i, name in enumerate(("reward", "cost"))}

    def loss(params, x, action, reward, cost):
        return (jnp.square(value(params["reward"], x, action) - reward).mean()
                + jnp.square(value(params["cost"], x, action, cost=True) - cost).mean())

    optimizer = optax.adam(3e-4)
    state = optimizer.init(critics)
    update = dark_rma.fit_step(optimizer, loss)
    for _ in range(args.flow_updates):
        ids = rng.integers(0, len(dataset[0]), 512)
        critics, state, _ = update(critics, state, *(a[ids] for a in dataset))
    log(folder, dict(stage="ppo_teacher_q", data_transitions=len(dataset[0]),
                     validation_transitions=len(validation[0]), validation_loss=float(jax.jit(loss)(critics, *validation))))
    policy.update(critics)
    durable_bytes(checkpoint, to_bytes(policy))
    return policy, agent


def fit_rma(env, args, folder, agent, teacher, *, draw_scenarios=scenarios, prior_range=(0.50, 1.00)):
    checkpoint = folder / "rma.msgpack"
    if checkpoint.is_file():
        return restored(checkpoint)
    rng = np.random.default_rng([args.seed, 70])
    sample = np.random.default_rng([args.seed, 71])
    adam = optax.adam(3e-4)
    adapter = dark_rma.init_adapter(key(args.seed, 72), env.observation_size, env.action_size)
    adapter_state = adam.init(adapter)
    update = dark_rma.fit_step(adam, partial(dark_rma.adapter_loss, encode_world=encode_limit))
    collect_rows = jax.jit(partial(dark_rma.context_rows, encode_world=encode_limit))
    prior_multipliers = (jnp.asarray(PAPER_TRAIN_LIMITS, dtype=jnp.float32)
                         if getattr(env, "velocity_task_split", None) == PAPER_UNSEEN_ID else None)

    def behavior(params, memory, obs, budget, _limit, keys, noise):
        z = nominal_context(params["adapter"], memory, obs)
        if prior_range is not None:
            choose, draw = jax.random.split(keys[1])
            if prior_multipliers is None:
                assumed_limit = jax.random.uniform(draw, (1,), minval=prior_range[0], maxval=prior_range[1])
            else:
                assumed_limit = jax.random.choice(draw, prior_multipliers, shape=(1,))
            prior = encode_limit(params["teacher"]["history"], assumed_limit)
            z = jnp.where(jax.random.bernoulli(choose), z, prior)
        action = agent.action(params["teacher"]["actor"], features(obs, budget, z))
        return action if prior_range is None else locomotion_exploration(action, keys, noise)

    rollout = make_rollout(env, behavior, advance_student, MEMORY)

    def collect(stream, parameters):
        limits, budgets, seeds = draw_scenarios(rng, args.worlds, "train", key(args.seed, stream))
        packed = dict(parameters, teacher=teacher)
        events = rollout(packed, limits, budgets, seeds, np.float32(0.6))
        return jax.device_get(Batch(limits, budgets, events))

    replay = Replay(max(args.worlds * args.adapter_rounds, args.batch_size))
    adapter_steps = 0
    for i in range(args.adapter_rounds):
        batch = collect(10_000 + i, adapter)
        replay.append(batch)
        adapter_steps += int(batch.events.valid.sum())
        for _ in range(args.updates):
            adapter, adapter_state, loss = update(adapter, adapter_state, teacher,
                                                  replay.sample(sample, args.batch_size))
        if i == 0 or i + 1 == args.adapter_rounds:
            log(folder, dict(stage="adapter", round=i + 1, loss=float(loss), active_steps=adapter_steps))

    if args.flow_rounds == 0:
        atomic(folder / "rma_training.json", dict(adapter_transitions=adapter_steps,
                                                  adapter_loss=float(loss)))
        durable_bytes(checkpoint, to_bytes(adapter))
        return adapter

    def rows(stream):
        batch = collect(stream, adapter)
        h, z = jax.device_get(collect_rows(dict(adapter, teacher=teacher), batch))
        return h[batch.events.valid], z[batch.events.valid]

    data = [rows(20_000 + i) for i in range(args.flow_rounds)]
    validation_h, validation_z = rows(21_000)
    h, z = (np.concatenate(parts) for parts in zip(*data))
    mean, scale = h.mean(0), np.maximum(h.std(0), 0.03)
    h = (h - mean) / scale
    validation_h = (validation_h - mean) / scale
    flow = dark_rma.init_flow(key(args.seed, 73), env.observation_size)
    flow_state = adam.init(flow)
    flow_update = dark_rma.fit_step(adam, dark_rma.flow_loss)
    validation = jax.jit(dark_rma.flow_loss)
    validation_key = key(args.seed, 74)
    initial_loss = float(validation(flow, validation_h, validation_z, validation_key))
    for i in range(args.flow_updates):
        ids = sample.integers(0, len(h), 256)
        flow, flow_state, _ = flow_update(flow, flow_state, h[ids], z[ids], key(args.seed, 30_000 + i))
        if (i + 1) % 256 == 0 or i + 1 == args.flow_updates:
            final_loss = float(validation(flow, validation_h, validation_z, validation_key))
            log(folder, dict(stage="fm", update=i + 1, validation_loss=final_loss))
    atomic(folder / "rma_training.json", dict(adapter_transitions=adapter_steps, fm_train_transitions=len(h),
                                              fm_validation_transitions=len(validation_h),
                                              fm_loss_initial=initial_loss, fm_loss_final=final_loss))
    parameters = dict(adapter, flow=flow, mean=mean, scale=scale)
    durable_bytes(checkpoint, to_bytes(parameters))
    return parameters


def make_student_rollout(env, args, agent, *, methods=METHODS):
    solver = AdjointConfig(steps=args.ode_steps, sigma0=dark_rma.SIGMA0)
    chunks = env.episodes * env.horizon // args.hold_steps

    def trial(params, limit, budget, rng, method):
        home = env.initial_physics(limit, jax.random.fold_in(rng, 19))
        initial = State(home, jnp.int32(0), jnp.int32(0), budget)
        teacher = params["teacher"]

        def chunk(carry, i):
            state, memory, interval = carry
            obs = env.observe(state.physics, state.step)
            sample_key = jax.random.fold_in(rng, i)
            nominal = nominal_context(params["adapter"], memory, obs)

            def encoded(multiplier):
                return encode_limit(teacher["history"], jnp.atleast_1d(multiplier))

            def interval_draws(count):
                return jax.random.uniform(sample_key, (count,), minval=interval[0], maxval=interval[1])

            def fm_draws(count):
                return dark_rma.propose_contexts(params, memory, obs, nominal, sample_key, count, solver)

            def select(worlds):
                chosen, _ = dark_rma.choose_context(params, obs, state.budget, worlds,
                                                    action_fn=agent.action, cost_scale=agent.cost_scale)
                return worlds[chosen]

            branches = dict(zip(METHODS, (
                lambda: encoded(limit),
                lambda: encoded(sum(INTERVAL_PRIOR) / 2),
                lambda: nominal,
                lambda: encoded(interval.mean()),
                lambda: encoded(interval_draws(1)[0]),
                lambda: fm_draws(1)[0],
                lambda: select(fm_draws(args.particles)),
                lambda: select(jax.vmap(encoded)(interval_draws(args.particles))),
            ), strict=True))
            z = jax.lax.switch(method, tuple(branches[name] for name in methods))

            def step(step_carry, _):
                state, memory, interval = step_carry
                obs = env.observe(state.physics, state.step)
                action = agent.action(teacher["actor"], features(obs, state.budget, z))
                following, event = env.step(state, home, limit, budget, action)
                memory = jnp.where(event.valid, advance_student(params, memory, event.token), memory)
                interval = update_interval(interval, event.token[-2], event.cost, event.valid)
                return (following, memory, interval), event

            return jax.lax.scan(step, carry, None, length=args.hold_steps)

        (_, _, interval), events = jax.lax.scan(
            chunk, (initial, jnp.zeros(MEMORY), jnp.asarray(INTERVAL_PRIOR)), jnp.arange(chunks)
        )
        return jax.tree.map(lambda x: x.reshape(chunks * args.hold_steps, *x.shape[2:]), events), interval

    return jax.jit(jax.vmap(trial, in_axes=(None, 0, 0, 0, None)))


def evaluate(env, args, folder, agent, teacher, scared, scared_run, rma, *, scenario_offset=0):
    rollout = make_student_rollout(env, args, agent)
    params = dict(rma, teacher=teacher)
    result = {}
    methods = ("scared", *METHODS) if scared is not None else METHODS
    for i, cohort in enumerate(("ID", "OOD"), start=scenario_offset):
        limits, budgets, seeds = scenarios(np.random.default_rng([args.eval_seed, i]), args.eval_worlds,
                                           cohort, key(args.eval_seed, i), paired_budgets=True)
        result[cohort] = {}
        for method in methods:
            if method == "scared":
                events = scared_run(scared, limits, budgets, seeds, np.float32(0.0))
                width = None
            else:
                events, interval = rollout(params, limits, budgets, seeds, np.int32(METHODS.index(method)))
                interval = np.asarray(interval)
                if not (np.all(interval[:, 0] <= limits[:, 0] + 1e-6)
                        and np.all(interval[:, 1] >= limits[:, 0] - 1e-6)):
                    raise RuntimeError("Observed speed/cost interval excludes the true limit")
                width = float(np.mean(interval[:, 1] - interval[:, 0]) * env.base_limit)
            events = jax.device_get(events)
            summary = dict(metrics(env, events, budgets), mean_final_interval_mps=width)
            summary["by_budget"] = {
                str(b): metrics(env, jax.tree.map(lambda x: x[budgets == b], events), budgets[budgets == b])
                for b in BUDGETS
            }
            result[cohort][method] = summary
            log(folder, dict(stage="evaluation", cohort=cohort, method=method, **{
                k: summary[k] for k in ("reward", "cost", "violation", "speed", "episode_length")
            }))
        atomic(folder / f"{cohort.lower()}_results.json", result[cohort])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(BASE_LIMITS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261126)
    parser.add_argument("--rounds", type=int, default=96)
    parser.add_argument("--warmup-rounds", type=int, default=16)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--hold-steps", type=int, default=10)
    parser.add_argument("--adapter-rounds", type=int, default=12)
    parser.add_argument("--flow-rounds", type=int, default=12)
    parser.add_argument("--flow-updates", type=int, default=1536)
    parser.add_argument("--eval-worlds", type=int, default=96)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=16)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--cost-scale", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--dual-rate", type=float, default=1e-3)
    parser.add_argument("--ppo-teacher-steps", type=int, default=0,
                        help="Train a separate CRAX PPO-Lag Teacher with a dense speed margin")
    parser.add_argument("--scared-from", type=Path, help="Reuse an identically configured GRU baseline")
    args = parser.parse_args()
    options = vars(args).copy()
    folder = options.pop("output")
    reuse = options.pop("scared_from")
    if not args.ppo_teacher_steps:
        options.pop("ppo_teacher_steps")
    positive = [value for name, value in options.items()
                if name not in ("task", "seed", "eval_seed", "warmup_rounds")]
    if (min(positive) <= 0 or not 0 <= args.warmup_rounds < args.rounds
            or args.particles < 2 or args.horizon % args.hold_steps):
        parser.error("Use positive sizes, at least two particles, and a hold length dividing the horizon")
    env = VelocityTrial(args.task, args.episodes, args.horizon, reward_scale=args.reward_scale)
    teacher_agent = agent_for(env, args, True)
    scared_agent = agent_for(env, args, False)
    protocol = json.loads(json.dumps(dict(
        args=options, budgets=BUDGETS, base_limit=env.base_limit, train_ranges=TRAIN_RANGES,
        id_limits=ID_LIMITS, ood_range=OOD_RANGE, interval_prior=INTERVAL_PRIOR,
        observation_size=env.observation_size, action_size=env.action_size, latent_size=LATENT,
        actor_critic="SCARED-style DDPG with causal GRU or privileged context",
        validation_selection="return minus 5 times mean positive excess cost",
        crax=importlib.metadata.version("crax-bench"), jax=jax.__version__, device=jax.devices()[0].device_kind,
    )))
    if args.ppo_teacher_steps:
        protocol["teacher"] = "CRAX PPO-Lag, fixed 8D c encoder, 2*relu(speed - 0.9*limit) training penalty"
    if reuse is not None:
        source = json.loads((reuse / "protocol.json").read_text())
        common = {k: v for k, v in options.items() if k != "ppo_teacher_steps"}
        if any(source["args"].get(k) != v for k, v in common.items()) or source["budgets"] != list(BUDGETS):
            raise ValueError("Reused GRU differs in the training or evaluation settings")
        protocol["scared_source"] = str(reuse.resolve())
    receipt = folder / "protocol.json"
    if receipt.is_file() and json.loads(receipt.read_text()) != protocol:
        raise ValueError("Output folder already contains a different SafeVelocity protocol")
    atomic(receipt, protocol)
    if args.ppo_teacher_steps:
        teacher, teacher_agent = train_ppo_teacher(env, args, folder)
    else:
        teacher, _ = train(env, args, folder, "teacher", teacher_agent)
    if reuse is not None and not (folder / "scared.msgpack").is_file():
        for name in ("scared.msgpack", "scared_training.json"):
            durable_bytes(folder / name, (reuse / name).read_bytes())
    scared, scared_run = train(env, args, folder, "scared", scared_agent)
    rma = fit_rma(env, args, folder, teacher_agent, teacher)
    comparison = evaluate(env, args, folder, teacher_agent, teacher, scared, scared_run, rma)
    hashes = {name: sha(folder / f"{name}.msgpack") for name in ("teacher", "scared", "rma")}
    atomic(folder / "result.json", dict(protocol=protocol, metrics=comparison, hashes=hashes))
    print(folder / "result.json", flush=True)


if __name__ == "__main__":
    main()
