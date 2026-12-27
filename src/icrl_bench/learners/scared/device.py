"""Device replay and sequential, compiled SCARED updates for DarkPoint."""

from dataclasses import replace
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared.packing import Layout


def arguments(parser):
    parser.add_argument(
        "--execution",
        choices=("reference", "scan", "shared", "blackwell"),
        default="reference",
        help="Device replay and optional shared full-batch encoding",
    )
    parser.add_argument(
        "--preserve-microbatch-rng",
        action="store_true",
        help="Use the original microbatch random streams in shared execution",
    )
    parser.add_argument("--pack", action="store_true", help="Bucket short histories on eligible updates")
    parser.add_argument(
        "--async-replay", action="store_true", help="Overlap replay compression with learning"
    )


def options(args, batch, microbatch):
    mode = getattr(args, "execution", "reference")
    packed = getattr(args, "pack", False)
    overlap = getattr(args, "async_replay", False)
    preserve = getattr(args, "preserve_microbatch_rng", False)
    if preserve and (mode != "shared" or microbatch < 1 or batch % microbatch):
        raise ValueError("Restoring RNG partitions requires shared execution and a valid microbatch")
    if mode == "reference":
        if packed or overlap:
            raise ValueError("Packing and async replay require device replay")
        return {}
    if mode not in ("scan", "shared", "blackwell") or args.replay_trials < 1:
        raise ValueError("Choose a device profile and a positive replay capacity")
    fast = mode == "blackwell"
    if fast and "Blackwell" not in jax.devices()[0].device_kind:
        raise ValueError("The Blackwell profile requires a Blackwell GPU")
    if packed and (mode == "scan" or batch != 32):
        raise ValueError("Use B=32 and shared or blackwell for length buckets")
    return dict(
        execution=mode,
        learner_block=64,
        pack=packed,
        async_replay=overlap,
        effective_microbatch=microbatch if mode == "scan" else batch,
        rng_microbatch=microbatch if preserve or mode == "scan" else batch,
        learner_profile=mode,
        learner_attention="cudnn" if fast else "xla_block256",
        matmul_precision="tensorfloat32" if fast else "highest",
    )


@partial(jax.jit, donate_argnums=(0,))
def _insert(pool, positions, rows):
    return jax.tree.map(lambda p, r: p.at[positions].set(r, unique_indices=True), pool, rows)


class Replay:
    """Fixed size ring. Sampling indexes the oldest-to-newest order of the host runner."""

    def __init__(self, capacity, context_size):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.counts = np.zeros(capacity, dtype=np.int64)
        self.context_size = context_size
        self.size = self.next = 0
        self.data = None

    def append(self, rows, counts=None):
        capacity = len(self.counts)
        values = {k: rows[k][-capacity:] for k in learner.Batch._fields}
        if not self.context_size:
            values["context"] = None
        batch = learner.Batch(**values)
        n = len(batch.valid)
        if not n:
            return
        if counts is None:
            valid = np.asarray(batch.valid)
            if np.any(valid[:, 1:] & ~valid[:, :-1]):
                raise ValueError("Invalid replay prefix")
            counts = valid.sum(axis=1, dtype=np.int64)
        else:
            counts = np.asarray(counts)[-capacity:]
        if len(counts) != n or np.any(counts <= 0):
            raise ValueError("Replay contains an empty trial")
        positions = (self.next + np.arange(n, dtype=np.int32)) % capacity
        if self.data is None:
            self.data = jax.tree.map(lambda x: jnp.zeros((capacity, *x.shape[1:]), x.dtype), batch)
        self.data = _insert(self.data, positions, batch)
        self.counts[positions] = counts
        self.size = min(capacity, self.size + n)
        self.next = (self.next + n) % capacity

    def plan(self, rng, batch, block, remaining, use_utd):
        """Stop at the first full batch crossing the quota. Do not consume surplus RNG draws."""
        if not self.size or remaining < 1:
            raise ValueError("Expected a nonempty replay and a positive target")
        indices = np.zeros((block, batch), np.int32)
        total = 0
        for n in range(1, block + 1):
            ids = rng.integers(0, self.size, size=batch)
            indices[n - 1] = (ids + self.next - self.size) % len(self.counts)
            total += int(self.counts[indices[n - 1]].sum())
            if (total if use_utd else n) >= remaining:
                break
        return indices, n, total


METRICS = (
    "actor_loss",
    "critic_loss",
    "grad_norm",
    "lambda_value",
    "max_observed_episode_excess",
    "learning_rate",
    "valid_transitions",
)


def make_block(settings, seed, microbatch, *, mode, layout=None, rng_microbatch=None):
    fast = mode == "blackwell"
    shared = mode != "scan"
    if fast:
        settings = replace(settings, attention="cudnn")
    stream = jax.random.fold_in(jax.random.PRNGKey(seed), 2203)

    @jax.jit
    def run(state, pool, indices, length):
        def step(i, carry):
            state, _, total, first_bad = carry
            batch = jax.tree.map(lambda x: x[indices[i]], pool)
            key = jax.random.fold_in(stream, state["optimizer"].count)
            with jax.default_matmul_precision("tensorfloat32" if fast else "highest"):
                state, info = learner.learner_step(
                    state,
                    batch,
                    key,
                    settings,
                    microbatch=batch.features.shape[0] if shared else microbatch,
                    rematerialize=not shared,
                    reuse_full_batch_embedding=shared,
                    layout=layout,
                    rng_microbatch=rng_microbatch,
                )
            metrics = jnp.stack([info[k] for k in METRICS])
            ok = jnp.all(jnp.isfinite(metrics)) & info.get("packing_ok", True)
            first_bad = jnp.where((first_bad < 0) & ~ok, i, first_bad)
            return state, metrics, total + info["valid_transitions"], first_bad

        # Dynamic stop avoids a second compilation or a dummy update on the final partial block.
        carry = (state, jnp.zeros(len(METRICS)), jnp.int32(0), jnp.int32(-1))
        state, metrics, total, bad = jax.lax.fori_loop(0, length, step, carry)
        return state, (metrics, total, bad, state["optimizer"].count)

    return run


def schedule(counts, idx, n, layout):
    """Consecutive blocks with identical execution shapes. Never regroup optimizer updates."""
    packed = [layout is not None and layout.fits(counts[ids]) for ids in idx[:n]]
    start = 0
    for end in range(1, n + 1):
        if end == n or packed[end] != packed[start]:
            yield start, end, packed[start]
            start = end


class DeviceLearner:
    def __init__(self, args, settings, microbatch):
        self.replay = Replay(args.replay_trials, settings.context_size)
        self.layout = None
        if getattr(args, "pack", False):
            self.layout = Layout(0, 0, 35840) if settings.public_size else Layout()
        rng_size = microbatch if getattr(args, "preserve_microbatch_rng", False) else None
        self.blocks = {
            False: make_block(settings, args.seed, microbatch, mode=args.execution, rng_microbatch=rng_size)
        }
        if self.layout:
            self.blocks[True] = make_block(
                settings,
                args.seed,
                microbatch,
                mode=args.execution,
                layout=self.layout,
                rng_microbatch=rng_size,
            )

    def train(self, state, rng, progress, batch, target, use_utd, block=64):
        started = perf_counter()
        start_updates = progress["updates"]
        counter = "sampled_transitions" if use_utd else "updates"
        diagnostics = {}
        calls = packed_count = 0
        while progress[counter] < target:
            idx, n, expected = self.replay.plan(rng, batch, block, target - progress[counter], use_utd)
            seen = 0
            for start, end, packed in schedule(self.replay.counts, idx, n, self.layout):
                ids = np.zeros_like(idx)
                ids[: end - start] = idx[start:end]
                state, output = self.blocks[packed](state, self.replay.data, ids, np.int32(end - start))
                values, total, bad, count = jax.device_get(output)
                if bad >= 0:
                    raise FloatingPointError(f"Invalid SCARED update {progress['updates'] + int(bad) + 1}")
                if int(count) != progress["updates"] + end - start:
                    raise RuntimeError("Device and optimizer ledger disagree")
                progress["updates"] = int(count)
                seen += int(total)
                diagnostics = dict(zip(METRICS, map(float, values), strict=True))
                calls += 1
                if packed:
                    packed_count += end - start
            if seen != expected:
                raise RuntimeError("Device and replay ledger disagree")
            progress["sampled_transitions"] += seen
        elapsed = perf_counter() - started
        updates = progress["updates"] - start_updates
        diagnostics.update(
            learner_seconds=elapsed,
            learner_blocks=calls,
            learner_updates=updates,
            packed_updates=packed_count,
            learner_ms_per_update=1000 * elapsed / updates if updates else None,
        )
        return state, diagnostics
