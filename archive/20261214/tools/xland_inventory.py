"""How many catalogue entries contain all objects seen at episode starts?"""

from pathlib import Path

import jax
import numpy as np
import xminigrid as x


def remaining(catalogue, observations, actual):
    # Require at least the maximum multiplicity seen simultaneously, never sum over resets.
    seen = {}
    candidates = None
    for view in observations:
        values, counts = np.unique(view[view >= 3 * 256], return_counts=True)
        for value, count in zip(values, counts):
            if seen.get(value, 0) >= count:
                continue
            seen[value] = count
            if candidates is None:
                candidates = np.flatnonzero((catalogue == value).sum(1) >= count)
            else:
                candidates = candidates[(catalogue[candidates] == value).sum(1) >= count]
        if candidates is not None and actual not in candidates:
            raise AssertionError("False exclusion")
        yield len(catalogue) if candidates is None else len(candidates)


def main():
    root = Path("runs/xland_audit")
    env, p = x.make("XLand-MiniGrid-R1-9x9")
    n = 256
    k = 20
    for dataset in ["trivial-21k", "small-1m"]:
        rng = np.random.default_rng(2026121303)
        b = x.load_benchmark(dataset)
        ids = rng.choice(b.num_rulesets(), n, replace=False)

        @jax.jit
        @jax.vmap
        def reset(i, key):
            return env.reset(p.replace(ruleset=b.get_ruleset(i)), key).observation

        seeds = rng.integers(0, 2**32, (k, n, 2), dtype=np.uint32)
        views = (
            np.stack([np.asarray(reset(ids, s)) for s in seeds]).astype(np.uint16).transpose(1, 0, 2, 3, 4)
        )
        tiles = np.asarray(b.init_tiles, dtype=np.uint16)
        catalogue = tiles[:, :, 0] * 256 + tiles[:, :, 1]
        views = views[..., 0] * 256 + views[..., 1]
        results = np.array([list(remaining(catalogue, obs, i)) for i, obs in zip(ids, views)])
        np.savez_compressed(
            root / (dataset + "_inventory.npz"), ids=ids, counts=results, views=views, keys=seeds
        )
        for step in [1, 2, 5, 10, 20]:
            counts = results[:, step - 1]
            print(dataset, step, "median", np.median(counts), "unique", sum(counts == 1), flush=True)


if __name__ == "__main__":
    main()
