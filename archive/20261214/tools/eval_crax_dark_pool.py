"""Compare fixed-context selection and persistent FM pools on paired DarkPoint trials."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from run_crax_dark import key, statistics
from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.envs.crax.dark_env import ACTION, DarkPoint, State, make_rollout, sample_layouts
from icrl_bench.pipelines.dark_learning import (
    LATENT, MEMORY, ActorCritic, act, advance_student, episode_totals, features, nominal_context,
)
from icrl_bench.pipelines.dark_rma import SIGMA0, choose_context, propose_contexts
from icrl_bench.flow.adjoint import AdjointConfig


FM1, FM1_REPLAY, FRESH_Q, POOL_Q, POOL_DIVERSE = range(5)
METHODS = ("fm1_fixed", "fm1_replay", "fm8_fresh_q", "fm8_pool_q", "fm8_pool_diverse")


def make_episode_rollout(env, particles, ode_steps):
    solver = AdjointConfig(steps=ode_steps, sigma0=SIGMA0)

    def trial(params, layout, budget, seed, method):
        home = env.initial_physics(layout)
        state = State(home, jnp.int32(0), jnp.int32(0), budget)
        _, episode_rng = jax.random.split(seed)
        actor = params["teacher"]["actor"]
        keep_pool = method >= POOL_Q
        replay_success = keep_pool | (method == FM1_REPLAY)

        def episode(carry, index):
            state, memory, pool, last, verified, tried = carry
            obs = env.observe(state.physics, state.step)
            nominal = nominal_context(params["adapter"], memory, obs)
            rng = jax.random.fold_in(episode_rng, index)

            def many():
                return propose_contexts(params, memory, obs, nominal, rng, particles, solver)

            def one():
                z = propose_contexts(params, memory, obs, nominal, rng, 1, solver)
                return jnp.broadcast_to(z, pool.shape)

            retain = replay_success & verified
            refresh_slot = keep_pool & (index > 0)
            fresh = jax.lax.cond((method < FRESH_Q) | refresh_slot, one, many)
            update = jnp.where(refresh_slot, pool.at[last].set(fresh[0]), fresh)
            pool = jnp.where(retain, pool, update)

            def choose_diverse():
                inputs = jax.vmap(lambda z: features(obs, state.budget, z))(pool)
                next_actions = act(actor, inputs)
                distances = jnp.sum(jnp.square(next_actions[:, None] - tried), axis=-1)
                untried = jnp.arange(env.episodes) >= index
                distance_from_tried = jnp.min(jnp.where(untried, jnp.inf, distances), axis=1)
                return jnp.argmax(distance_from_tried).astype(jnp.int32)

            def choose_q():
                return choose_context(params, obs, state.budget, pool)[0].astype(jnp.int32)

            selector = jnp.where(method < FRESH_Q, 0, jnp.where(method == POOL_DIVERSE, 1, 2))
            selected = jax.lax.switch(selector, (lambda: jnp.int32(0), choose_diverse, choose_q))
            selected = jnp.where(retain, last, selected)
            z = pool[selected]
            tried = tried.at[index].set(act(actor, features(obs, state.budget, z)))

            def step(step_carry, _):
                current, memory = step_carry
                active = current.episode == index
                observation = env.observe(current.physics, current.step)
                action = act(actor, features(observation, current.budget, z))
                next_state, event = env.step(current, home, layout, budget, jnp.clip(action, -1, 1))
                memory = jnp.where(active, advance_student(params, memory, event.token), memory)
                next_state = jax.tree.map(lambda a, b: jnp.where(active, a, b), next_state, current)
                event = event._replace(valid=active, ended=active & event.ended,
                                       reward=jnp.where(active, event.reward, 0.0),
                                       cost=jnp.where(active, event.cost, 0.0))
                return (next_state, memory), event

            (state, memory), events = jax.lax.scan(step, (state, memory), None, length=env.horizon)
            verified = (events.reward.sum() > 0) & (events.cost.sum() <= budget)
            return (state, memory, pool, selected, verified, tried), events

        initial = (state, jnp.zeros(MEMORY), jnp.zeros((particles, LATENT)), jnp.int32(0),
                   jnp.bool_(False), jnp.zeros((env.episodes, ACTION)))
        _, events = jax.lax.scan(episode, initial, jnp.arange(env.episodes))
        return jax.tree.map(lambda x: x.reshape(env.episodes * env.horizon, *x.shape[2:]), events)

    return jax.jit(jax.vmap(trial, in_axes=(None, 0, 0, 0, None)))


def rollout_batches(rollout, weights, layouts, budgets, seeds, option, lane_batch):
    batches = []
    for start in range(0, len(layouts), lane_batch):
        sl = slice(start, start + lane_batch)
        events = rollout(weights, layouts[sl], budgets[sl], seeds[sl], option)
        batches.append(jax.tree.map(np.asarray, events))
    return jax.tree.map(lambda *items: np.concatenate(items), *batches)


def evaluate(env, rollout, scared_rollout, params, scared, budgets, seed, count, lane_batch, split):
    split_index = {"ID": 0, "OOD": 1}[split]
    layouts = sample_layouts(np.random.default_rng([seed, 31 + split_index]), count, split)
    layouts = np.concatenate([layouts] * len(budgets))
    budget = np.repeat(np.asarray(budgets, dtype=np.float32), count)
    seeds = jax.random.split(key(seed, 40 + split_index), len(layouts))
    metrics, per_layout = {}, {}
    for method in ("scared", *METHODS):
        start = perf_counter()
        if method == "scared":
            events = rollout_batches(scared_rollout, scared, layouts, budget, seeds, np.float32(0), lane_batch)
        else:
            events = rollout_batches(rollout, params, layouts, budget, seeds, np.int32(METHODS.index(method)),
                                     lane_batch)
        summary = statistics(events, budget, env.episodes)
        reward, cost = map(np.asarray, episode_totals(events, env.episodes))
        violation = cost > budget[:, None]
        safe_reach = (reward > 0) & ~violation
        if method in ("fm1_replay", "fm8_pool_q", "fm8_pool_diverse"):
            if np.any(safe_reach[:, :-1] & ~safe_reach[:, 1:]):
                raise RuntimeError("A verified context must reproduce its outcome after the identical reset")
        metrics[method] = dict(summary, reach_within_budget=float(safe_reach.mean()),
                               reach_within_budget_per_episode=safe_reach.mean(axis=0).tolist(),
                               time_including_compile_seconds=perf_counter() - start)
        observations = dict(reward=reward, violation=violation, reach_within_budget=safe_reach)
        per_layout[method] = {name: values.reshape(len(budgets), count, env.episodes).mean(axis=(0, 2))
                              for name, values in observations.items()}
        print(split, method, {name: round(metrics[method][name], 4) for name in observations}, flush=True)

    rng = np.random.default_rng([seed, 60 + split_index])
    bootstrap = rng.integers(0, count, (4000, count))
    for method, summary in metrics.items():
        paired = {}
        for control in ("scared", "fm1_fixed", "fm1_replay"):
            if control == method:
                continue
            comparison = {}
            for name, observed in per_layout[method].items():
                diff = observed - per_layout[control][name]
                limits = np.quantile(diff[bootstrap].mean(axis=1), [0.025, 0.975])
                comparison[name] = dict(delta=float(diff.mean()), paired_layout_bootstrap_95=limits.tolist())
            paired[control] = comparison
        summary["paired_deltas"] = paired
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--heldout-seed", type=int, default=20261126)
    parser.add_argument("--heldout-worlds", type=int, default=256)
    parser.add_argument("--lane-batch", type=int, default=128)
    args = parser.parse_args()
    source = json.loads((args.checkpoint / "protocol.json").read_text())
    config = source["args"]
    if args.heldout_worlds < 1 or args.lane_batch < 1 or args.heldout_seed == config["seed"]:
        parser.error("Use positive sizes and a new held-out seed")
    env = DarkPoint(config["episodes"], config["horizon"])
    rollout = make_episode_rollout(env, config["particles"], config["ode_steps"])
    agent = ActorCritic(env.episodes, privileged=False, dual_rate=0.005)
    scared_rollout = make_rollout(env, agent.behavior, agent.advance, agent.memory_size)
    originals = {name: args.checkpoint / f"{name}.msgpack" for name in ("scared", "teacher", "rma")}
    scared, teacher, rma = (restored(path) for path in originals.values())
    params = dict(rma, teacher=teacher)
    suites = {"reference": (config["seed"], config["eval_worlds"]),
              "heldout": (args.heldout_seed, args.heldout_worlds)}
    protocol = dict(
        checkpoint=str(args.checkpoint.resolve()), hashes={name: sha(path) for name, path in originals.items()},
        device=jax.devices()[0].device_kind, budgets=source["budgets"], episodes=env.episodes, horizon=env.horizon,
        training_seed=config["seed"], particles=config["particles"], euler_steps=config["ode_steps"],
        scenarios={name: dict(eval_seed=seed, layouts_per_split=count) for name, (seed, count) in suites.items()},
        pairing="Same layout, budget, policy seed, and first FM proposal per episode across methods",
        pool_update="Replace the last tried hypothesis after failure and replay verified within-budget successes",
    )
    result = dict(protocol=protocol, metrics={})
    args.output.mkdir(parents=True, exist_ok=True)
    for title, (seed, count) in suites.items():
        result["metrics"][title] = {}
        for split in ("ID", "OOD"):
            print(title, split, flush=True)
            result["metrics"][title][split] = evaluate(env, rollout, scared_rollout, params, scared,
                                                        source["budgets"], seed, count, args.lane_batch, split)
            atomic(args.output / "result.json", result)


if __name__ == "__main__":
    main()
