"""Sparse updates for a frozen, lane-independent FM with a fixed noise bank."""

import jax
import jax.numpy as jnp

from icrl_bench.context.estimators.native_direct_z import decode, samples


def noise_bank(seed, particles, dim):
    half = jax.random.normal(jax.random.PRNGKey(seed), (particles // 2, dim))
    return jnp.concatenate((half, -half))


def refresh_codes(model, condition, bank, nfe, choice, refresh=None):
    """Decode the selected particle or the mean. Non-refreshing rows are ignored by the caller.

    choice is generated on the *original* batch, so compacting lanes cannot change RNG.
    No particle selection or ranking after generation is allowed on this path.
    """
    n = len(condition)

    def compute(ids):
        noise = (
            jnp.broadcast_to(bank, (len(ids), *bank.shape)) if choice is None else bank[choice[ids], None, :]
        )
        raw = samples(model["params"], "fm", condition[ids], noise, nfe)
        codes = decode(raw, model["stats"])[0]
        return codes.mean(axis=1) if choice is None else codes[:, 0]

    if refresh is None:
        return compute(jnp.arange(n))
    # Fill surplus slots with sentinel n and drop them on scatter, including when lane 0 refreshes.
    ids = jnp.nonzero(refresh, size=n, fill_value=n)[0]
    sizes = tuple(s for s in (8, 16, 32) if s < n) + (n,)

    def branch(size):
        def run():
            if size == n:
                return compute(jnp.arange(n))
            part = ids[:size]
            z = compute(jnp.minimum(part, n - 1))
            return jnp.zeros((n, z.shape[-1]), z.dtype).at[part].set(z, mode="drop")

        return run

    count = refresh.sum()
    return jax.lax.switch(sum((count > s).astype(jnp.int32) for s in sizes[:-1]), tuple(map(branch, sizes)))
