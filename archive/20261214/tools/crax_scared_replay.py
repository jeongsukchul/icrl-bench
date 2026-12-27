"""Durable replay chunks referenced by a SCARED learner checkpoint."""

import os

import torch


def save_atomic(path, value):
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save_chunk(folder, start, records):
    directory = folder / "replay_chunks"
    directory.mkdir(exist_ok=True)
    save_atomic(directory / f"{start:012d}.pt", [(torch.from_numpy(trace), float(budget))
                                                   for trace, budget in records])
    return start, len(records)


def restore(folder, record, replay, incremental):
    count = record["progress"][0]
    first = max(0, count - len(replay))
    if "replay" in record:
        rows = record["replay"]
        if len(rows) != count - first:
            raise RuntimeError("Learner checkpoint has an incomplete replay buffer")
        for slot, (trace, budget) in enumerate(rows):
            replay[slot] = trace.numpy(), budget
        if incremental and rows:
            return [save_chunk(folder, first, [replay[index % len(replay)] for index in range(first, count)])]
        return []

    chunks = record["replay_chunks"]
    cursor = first
    for start, size in chunks:
        stop = start + size
        if stop <= first:
            continue
        if max(first, start) != cursor or stop > count:
            raise RuntimeError("Learner replay chunks do not cover the committed buffer")
        rows = torch.load(folder / "replay_chunks" / f"{start:012d}.pt", map_location="cpu", weights_only=True)
        if len(rows) != size:
            raise RuntimeError(f"Incomplete replay chunk at trajectory {start}")
        for index in range(cursor, stop):
            trace, budget = rows[index - start]
            replay[index % len(replay)] = trace.numpy(), budget
        cursor = stop
    if cursor != count:
        raise RuntimeError("Learner replay has missing committed trajectories")
    return list(chunks)
