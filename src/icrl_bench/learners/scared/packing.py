"""Static shapes for execution of one already-sampled logical SCARED batch."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Layout:
    short_rows: int = 24
    short_steps: int = 768
    critic_tokens: int = 20480

    def fits(self, lengths):
        """Host preflight, using the same counts used for the UTD ledger."""
        if self.short_rows == 0:
            return lengths.sum() <= self.critic_tokens
        return (
            len(lengths) > self.short_rows > 0
            and np.count_nonzero(lengths <= self.short_steps) >= self.short_rows
            and lengths.sum() <= self.critic_tokens
        )


class Packing(NamedTuple):
    short: jax.Array
    long: jax.Array
    frames: int
    tokens: jax.Array
    fits: jax.Array

    @classmethod
    def build(cls, valid, layout):
        n, steps = valid.shape
        if not (
            0 <= layout.short_rows < n
            and (layout.short_rows == 0 or 0 < layout.short_steps < steps)
            and 0 < layout.critic_tokens <= n * steps
        ):
            raise ValueError("Invalid SCARED sequence bucket")
        lengths = valid.sum(1)
        # Explicit policies read the public observation and latent directly.
        order = jnp.argsort(lengths) if layout.short_rows else jnp.arange(n)
        short = order[: layout.short_rows]
        long = order[layout.short_rows :]
        tokens = jnp.nonzero(valid.ravel(), size=layout.critic_tokens, fill_value=valid.size)[0]
        # The host selects the dense path for overflow. Guard a corrupted count or non-prefix mask.
        short_fit = lengths[short].max() <= layout.short_steps if layout.short_rows else True
        fits = short_fit & (lengths.sum() <= layout.critic_tokens) & ~jnp.any(valid[:, 1:] & ~valid[:, :-1])
        return cls(short, long, layout.short_steps + 1, tokens, fits)

    def encode(self, layers, x):
        """After dropout, keep t+1 for bootstrap and never concatenate distinct histories in time."""
        if self.short.size == 0:
            return layers(x)
        a = layers(x[self.short, : self.frames])
        b = layers(x[self.long])
        out = jnp.zeros_like(x).at[self.short, : self.frames].set(a)
        return out.at[self.long].set(b)

    def critic(self, compute, weights, h, actions, discounts):
        """Each critic is pointwise, so flatten valid positions after temporal encoding."""
        n, t = h.shape[:2]

        # Each padding slot has a distinct out-of-bounds index. Clamping them to
        # one real token made repeated GPU backward passes nondeterministic.
        idx = jnp.where(self.tokens < n * t, self.tokens, n * t + jnp.arange(len(self.tokens)))

        def take(x):
            return jnp.take(
                x.reshape(n * t, *x.shape[2:]),
                idx,
                axis=0,
                mode="fill",
                fill_value=0.0,
                unique_indices=True,
                indices_are_sorted=True,
            )[None]

        q = compute(weights, take(h), take(actions), discounts)[0]
        out = (
            jnp.zeros((n * t, *q.shape[1:]), q.dtype)
            .at[idx]
            .set(q, mode="drop", unique_indices=True, indices_are_sorted=True)
        )
        return out.reshape(n, t, *q.shape[1:])
