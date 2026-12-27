"""XLand public rollouts used both offline and for closed-loop Student evaluation."""

import argparse
from pathlib import Path

import jax
import numpy as np

from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import BLOCKS, CHUNK, ENV, K, T, data
from icrl_bench.pipelines.xland import current, encode, marginal_logits, runner, seen, summary

# Keep existing script imports usable by external evaluation jobs.
__all__ = [
    "BLOCKS",
    "CHUNK",
    "ENV",
    "K",
    "T",
    "data",
    "current",
    "encode",
    "marginal_logits",
    "runner",
    "seen",
    "summary",
    "SOURCE",
    "DEST",
    "load_model",
    "collect",
]

SOURCE = Path("runs/xland_z64")
DEST = Path("runs/xland_posterior")


def load_model(seed, name):
    return restored(SOURCE / name / str(seed) / "policy-920.msgpack")["params"]


def collect(seed, split="train", batch=1024):
    root = DEST / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    worlds = data(SOURCE, split)
    rng = np.random.default_rng([20261214, seed, int(split == "valid")])
    teacher = load_model(seed, "teacher")
    goal = load_model(seed, "goal")
    rollout = runner()
    indices = rng.permutation(len(worlds.goal))
    transitions = 0
    for start in range(0, len(indices), batch):
        path = root / f"{split}-{start:05}.npz"
        if path.exists():
            with np.load(path) as f:
                transitions += int(f["length"].sum())
        else:
            ids = indices[start : start + batch]
            rs = jax.tree.map(lambda x: x[ids], worlds)
            keys = np.random.default_rng([seed, start, 20261215, int(split == "valid")]).integers(
                0, 2**32, (len(ids), K, 2, 2), dtype=np.uint32
            )
            obs, mask, r, lengths, _ = rollout(
                rs, keys, goal["actor_critic"], encode(goal, rs, True), None, keys[:, 0, 0]
            )
            transitions += int(lengths.sum())
            assert np.all(np.asarray(mask[:, ::BLOCKS]))
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                tokens=np.asarray(obs, dtype=np.float16),
                mask=mask,
                reward=r,
                length=lengths,
                target=encode(teacher, rs),
                index=ids,
            )
            tmp.replace(path)
        print(seed, split, start, transitions, flush=True)
        if transitions >= 30_000_000:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    collect(args.seed)
    collect(args.seed, "valid")
