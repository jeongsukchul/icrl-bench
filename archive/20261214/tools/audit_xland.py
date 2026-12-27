"""Public history collisions across distinct official XLand tasks. Requires xminigrid==0.9.3."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def keys(x):
    arr = np.ascontiguousarray(x).reshape(len(x), -1)
    return arr.view(np.dtype((np.void, arr.strides[0]))).ravel()


def census(bench, rng, same_goal=False):
    # Ignore only the input order of the initial objects. Rule execution order may matter.
    tiles = np.asarray(bench.init_tiles, dtype=np.uint16)
    ids = np.sort(tiles[:, :, 0] * 256 + tiles[:, :, 1], axis=1)
    if same_goal:
        ids = np.concatenate([ids, np.asarray(bench.goals)], axis=1)
    goals = keys(bench.goals)
    rules = keys(bench.rules)
    _, idx, inv, count = np.unique(keys(ids), return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    first = idx[inv]
    diff_goal = goals != goals[first]
    diff_rule = rules != rules[first]

    def group_size(flag):
        return int(count[np.unique(inv[flag])].sum())

    different = diff_goal | diff_rule
    # Pick one pair per group without sorting by target or inspecting any rollout.
    candidates = np.flatnonzero(different)
    rng.shuffle(candidates)
    _, pos = np.unique(inv[candidates], return_index=True)
    second = candidates[pos]
    pairs = np.stack([first[second], second], axis=1)
    rng.shuffle(pairs, axis=0)
    info = dict(
        tasks=len(ids),
        inventory_groups=len(idx),
        shared_inventory=int(np.sum(count[inv] > 1)),
        different_goal=group_size(diff_goal),
        different_rules=group_size(diff_rule),
        different_either=group_size(different),
        eligible_groups=len(second),
        max_group_size=int(count.max()),
    )
    return info, pairs


def make_probe(env, params):
    def run(rs, key, actions):
        p = params.replace(ruleset=rs)
        start = env.reset(p, key)

        def step(state, a):
            t = env.step(p, state, a)
            return t, (t.observation, t.reward, t.last())

        _, (obs, reward, end) = jax.lax.scan(step, start, actions)
        return start.observation, obs, reward, end

    @jax.jit
    def paired(rs, keys, actions):
        def one(i):
            return jax.vmap(run)(jax.tree.map(lambda x: x[:, i], rs), keys, actions)

        x, a, r, t = one(0)
        y, b, s, u = one(1)
        obs = jnp.any(a != b, axis=(2, 3, 4))
        reward = (r != s) | (t != u)
        different = obs | reward
        # Ignore all outputs after the first end of either task.
        length = jnp.argmax(t | u, axis=1) + 1
        first = jnp.where(different.any(1), different.argmax(1) + 1, actions.shape[1] + 1)
        rows = jnp.arange(len(first))
        col = jnp.minimum(first, actions.shape[1]) - 1
        hit = first <= length
        return (
            jnp.any(x != y),
            jnp.where(hit, first, 0),
            hit & obs[rows, col],
            hit & reward[rows, col],
            length,
        )

    return paired


def main():
    import xminigrid as x
    from xminigrid.types import RuleSet

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=2026121303)
    p.add_argument("--output", type=Path, default=Path("runs/xland_audit"))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--same-goal", action="store_true")
    args = p.parse_args()
    if args.same_goal:
        args.output = args.output / "same_goal"
    args.output.mkdir(parents=True, exist_ok=True)
    name = "XLand-MiniGrid-R1-9x9"
    env, params = x.make(name)
    probe = make_probe(env, params)
    for dataset in ("trivial-21k", "small-1m"):
        if args.same_goal and dataset == "trivial-21k":
            continue
        rng = np.random.default_rng(args.seed)
        bench = x.load_benchmark(dataset)
        info, pairs = census(bench, rng, args.same_goal)
        print(dataset, info, flush=True)
        pairs = pairs[: args.pairs]
        n = len(pairs)
        goals = np.asarray(bench.goals)[pairs]
        rules = np.asarray(bench.rules)[pairs]
        objects = np.asarray(bench.init_tiles)[pairs[:, 0]]
        # Couple placements by using the first ordering for both, including empty padding.
        rs = RuleSet(
            goal=jnp.asarray(goals),
            rules=jnp.asarray(rules),
            init_tiles=jnp.asarray(np.repeat(objects[:, None], 2, axis=1)),
        )
        info.update(
            dataset=dataset,
            pairs=n,
            env=name,
            horizon=params.max_steps,
            episodes=args.episodes,
            seed=args.seed,
            goal_changed=int((goals[:, 0] != goals[:, 1]).any(1).sum()),
            rule_changed=int((rules[:, 0] != rules[:, 1]).any((1, 2)).sum()),
        )
        (args.output / (dataset + ".json")).write_text(json.dumps(info, indent=2))
        seeds = rng.integers(0, 2**32, (args.episodes, n, 2), dtype=np.uint32)
        actions = rng.integers(
            0, env.num_actions(params), (args.episodes, n, params.max_steps), dtype=np.int32
        )
        records = []
        for k in range(args.episodes):
            bad, first, obs, rew, length = map(np.asarray, probe(rs, seeds[k], actions[k]))
            if bad or (length < 1).any():
                raise ValueError("different initial observation or missing end")
            records.append((first, obs, rew, length))
            f, o, r, lengths = map(np.stack, zip(*records))
            if k + 1 in {1, 2, 5, 10, args.episodes}:
                print(dataset, k + 1, "still identical", int((f == 0).all(0).sum()), "/", n, flush=True)
        np.savez_compressed(
            args.output / (dataset + ".npz"),
            pairs=pairs,
            seed=seeds,
            actions=actions,
            first_difference=f,
            obs_changed=o,
            reward_or_end_changed=r,
            paired_length=lengths,
            goals=goals,
            rules=rules,
            objects=objects,
        )


if __name__ == "__main__":
    main()
