"""Prepare fixed disjoint official task IDs and counterfactual pairs for PPO."""

from pathlib import Path

import numpy as np
import xminigrid as x


def prepare(root):
    rng = np.random.default_rng(2026121305)
    bench = x.load_benchmark("small-1m")
    with np.load(root.parent / "xland_audit/same_goal/small-1m.npz") as d:
        pairs = d["pairs"].reshape(-1)
    goals, rules, objects = map(np.asarray, (bench.goals, bench.rules, bench.init_tiles))
    count = np.count_nonzero(rules[:, :, 0], axis=1)
    eligible = np.isin(goals[:, 0], [1, 3, 11, 12, 13, 14])
    eligible[pairs] = False
    src = rng.permutation(np.flatnonzero(eligible & (count >= 1) & (count <= 2)))
    ood = rng.permutation(np.flatnonzero(eligible & (count >= 3)))
    splits = dict(train=src[512 : 512 + 65536], valid=src[:256], ID=src[256:512], OOD=ood[:256], paired=pairs)
    assert len(np.unique(np.concatenate(list(splits.values())))) == sum(map(len, splits.values()))
    assert (goals[pairs[::2]] == goals[pairs[1::2]]).all()
    root.mkdir(parents=True, exist_ok=True)
    for split, idx in splits.items():
        tiles = objects[idx]
        if split == "paired":
            code = tiles[:, :, 0].astype(np.uint16) * 256 + tiles[:, :, 1]
            assert np.array_equal(np.sort(code[::2]), np.sort(code[1::2]))
            tiles[1::2] = tiles[::2]
        print(split, len(idx), np.bincount(count[idx]))
        np.savez_compressed(root / f"{split}.npz", ids=idx, goals=goals[idx], rules=rules[idx], objects=tiles)


if __name__ == "__main__":
    prepare(Path("runs/xland_teacher"))
