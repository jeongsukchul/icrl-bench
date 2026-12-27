"""Test whether an identical reset admits plans with reversed return rankings."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xminigrid as x
from xminigrid.types import RuleSet


def probe(env, params):
    def rollout(rs, key, tape):
        p = params.replace(ruleset=rs)
        start = env.reset(p, key)

        def step(t, a):
            nxt = env.step(p, t, a)
            return nxt, (nxt.reward, nxt.last())

        _, (reward, end) = jax.lax.scan(step, start, tape)
        return jnp.where(end.any(), reward[end.argmax()], 0.0)

    @jax.jit
    def simulate(rs, keys, tapes):
        return jnp.stack(
            [jax.vmap(rollout)(jax.tree.map(lambda a: a[:, i], rs), keys, tapes) for i in (0, 1)]
        )

    return simulate


def ranking(result):
    """Strict plan preference swap, and disjoint sets of maximizers."""
    # Compare plans within a fixed task, then test whether the second task reverses the order.
    a, b = result[:, 0], result[:, 1]
    reversal = ((a[:, None] > a[None, :]) & (b[:, None] < b[None, :])).any((0, 1))
    conflict = ~(result == result.max(0)).all(1).any(0)
    assert not (conflict & ~reversal).any()
    return reversal, conflict


def main(root, plans=64, steps=96):
    env, p = x.make("XLand-MiniGrid-R1-9x9")
    test = probe(env, p)
    for dataset in ("trivial-21k", "small-1m"):
        if root.name == "same_goal" and dataset == "trivial-21k":
            continue
        with np.load(root / (dataset + ".npz")) as d:
            keys = d["seed"][0]
            rs = RuleSet(
                goal=d["goals"], rules=d["rules"], init_tiles=np.repeat(d["objects"][:, None], 2, axis=1)
            )
        rng = np.random.default_rng(2026121304)
        tapes = rng.choice(6, (plans, len(keys), steps), p=[0.4, 0.18, 0.18, 0.12, 0.12, 0.0]).astype(
            np.int32
        )
        result = np.stack([np.asarray(test(rs, keys, a)) for a in tapes])
        reversal, conflict = ranking(result)
        np.savez_compressed(
            root / (dataset + "_plans.npz"),
            actions=tapes,
            returns=result,
            reset=keys,
            reversal=reversal,
            disjoint_best=conflict,
        )
        print(
            dataset,
            len(keys),
            "any reward",
            (result.max((0, 1)) > 0).sum(),
            "both",
            (result.max(0) > 0).all(0).sum(),
            "reversal",
            reversal.sum(),
            "disjoint_best",
            conflict.sum(),
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/xland_audit"))
    main(parser.parse_args().root)
