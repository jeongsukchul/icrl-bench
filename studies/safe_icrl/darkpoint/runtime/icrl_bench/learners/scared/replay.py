"""Replay ring and resumable SCARED checkpoints for complete trials."""

import json
import os
import shutil

import jax
import numpy as np
from flax.serialization import from_bytes, to_bytes

from icrl_bench.artifacts import atomic, durable_bytes


class Replay:
    def __init__(self, capacity, shape, episodes):
        self.rows = [None] * capacity
        self.valid_counts = np.zeros(capacity, dtype=np.int64)
        self.count = 0
        self.shape = shape
        self.episodes = episodes

    def extend(self, frames, budgets):
        if frames.shape[1:] != self.shape or len(frames) != len(budgets):
            raise ValueError("Replay trajectories do not match the training protocol")
        if not (np.count_nonzero(frames[:, 1:, -4], axis=1) == self.episodes).all():
            raise ValueError("Each replay trajectory must include every inner episode reset")
        counts = np.count_nonzero(frames[:, 1:, -2], axis=1)
        for frame, budget, valid in zip(frames, budgets, counts, strict=True):
            slot = self.count % len(self.rows)
            self.rows[slot] = frame, budget
            self.valid_counts[slot] = valid
            self.count += 1

    def sample(self, rng, count, *, with_transition_count=False):
        ids = np.asarray(jax.random.randint(rng, (count,), 0, min(self.count, len(self.rows))))
        frames, budgets = zip(*(self.rows[index] for index in ids), strict=True)
        result = (jax.device_put(np.stack(frames)), jax.device_put(np.asarray(budgets, dtype=np.float32)))
        if with_transition_count:
            return (*result, int(self.valid_counts[ids].sum()))
        return result


def save_replay(folder, name, frames, budgets, *, compress=False):
    path = folder / name
    pending = path.with_suffix(".pending")
    save = np.savez_compressed if compress else np.savez
    with pending.open("wb") as out:
        save(out, frames=frames, budgets=budgets)
        out.flush()
        os.fsync(out.fileno())
    pending.replace(path)


def read_checkpoint(folder, state, replay, *, encoder, context_size=0, context_seed=None):
    metadata = json.loads((folder / "checkpoint.json").read_text())
    if metadata.get("encoder", "transformer") != encoder:
        raise ValueError("The checkpoint has a different trajectory encoder")
    if metadata.get("context_size", 0) != context_size or (
        context_size and metadata.get("context_seed") != context_seed
    ):
        raise ValueError("The checkpoint has a different privileged context encoding")
    state = jax.device_put(from_bytes(state, (folder / metadata["weights"]).read_bytes()))
    # Replay writes are chronological. Offset the ring when older chunks expired.
    chunks = metadata["chunks"]
    replay.count = metadata["trials"] - sum(item["count"] for item in chunks)
    for item in chunks:
        with np.load(folder / item["path"], allow_pickle=False) as chunk:
            replay.extend(chunk["frames"], chunk["budgets"])
    if replay.count != metadata["trials"]:
        raise RuntimeError("Replay chunks did not restore the checkpoint's trial count")
    return state, metadata


def import_replay(source, folder, metadata):
    imported = []
    for index, item in enumerate(metadata["chunks"]):
        original = source / item["path"]
        target = folder / f"imported-replay-{index:06d}.npz"
        if not (target.exists() and original.samefile(target)):
            try:
                os.link(original, target)
            except OSError:
                shutil.copyfile(original, target)
        imported.append({**item, "path": target.name})
    metadata["chunks"] = imported


def write_checkpoint(folder, state, progress, frames, budgets, rng, *, compress_replay=False):
    chunks = list(progress["chunks"])
    if frames is None:
        weights = f"learner-updates-{progress['updates']:06d}.msgpack"
    else:
        index = progress["rounds"]
        weights = f"learner-{index:06d}.msgpack"
        chunk = f"replay-{index:06d}.npz"
        save_replay(folder, chunk, frames, budgets, compress=compress_replay)
        chunks.append({"path": chunk, "count": len(budgets)})
    durable_bytes(folder / weights, to_bytes(state))
    previous_weights = progress["weights"]
    buffered = sum(item["count"] for item in chunks)
    expired = []
    while buffered - chunks[0]["count"] >= progress["replay_capacity"]:
        oldest = chunks.pop(0)
        buffered -= oldest["count"]
        expired.append(oldest["path"])
    progress.update(weights=weights, chunks=chunks, environment_rng=rng.bit_generator.state)
    atomic(folder / "checkpoint.json", progress)
    if previous_weights is not None and previous_weights != weights:
        (folder / previous_weights).unlink(missing_ok=True)
    for path in expired:
        (folder / path).unlink(missing_ok=True)
