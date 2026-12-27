"""Spot-check logged actions in native dm_alchemy, with shuffled visible potion slots."""

from task import MAPS, X, SEEDS
from pathlib import Path
import os
import numpy as np

R = Path(os.environ["ROOT"])
EVAL = 2026122011
METHODS = ("full_point", "full_gaussian", "full_fm", "axis_point", "axis_gaussian", "axis_fm")
from dm_alchemy import symbolic_alchemy as al
from dm_alchemy.types import utils as au, stones_and_potions as ap
import json


def replay():
    base = al.get_symbolic_alchemy_level("plain", seed=EVAL)
    base.reset()
    c = base._chemistry
    rng = np.random.default_rng(EVAL + 90)
    total = 0
    for s in SEEDS:
        raw = np.load(R / f"out/{s}/eval.npz")
        action, rew, outcome = [raw[k][0, :, :, 1, 0] for k in ("action", "reward", "outcome")]
        for u, (perm, dirs) in enumerate(MAPS):
            chem = au.Chemistry(ap.PotionMap(list(perm), list(dirs)), c.stone_map, c.graph, c.rotation)
            for split in (0, 1):
                seq = raw["axes"][split, 0]
                pots, stones = [], []
                for axis in seq:
                    colors = rng.permutation(6)
                    pots.append(
                        [
                            ap.LatentPotion(perm[col // 2], (int(col % 2) * 2 - 1) * dirs[perm[col // 2]])
                            for col in colors
                        ]
                    )
                    stones.append([ap.LatentStone(X[axis].copy())])
                env = al.get_symbolic_alchemy_fixed(
                    au.EpisodeItems(pots, stones), chem, max_steps_per_trial=2
                )
                for m in range(len(METHODS)):
                    step = env.reset()
                    for k, axis in enumerate(seq):
                        obs = step.observation["symbolic_obs"]
                        assert np.array_equal(obs[:3], X[axis])
                        colors = np.rint(3 * (obs[15:27:2] + 1)).astype(int)
                        choice = action[m, split, u, k]
                        ix = int(np.flatnonzero(colors == choice)[0])
                        first = env.step(ix + 2)
                        visible = (first.observation["symbolic_obs"][:3] > 0) @ np.array([4, 2, 1])
                        assert not first.reward and visible == outcome[m, split, u, k]
                        step = env.step(1)
                        assert step.reward == rew[m, split, u, k] and step.last() == (k + 1 == len(seq))
                        total += 1
        print("verified", s, total, flush=True)
    (R / "reports/native.json").write_text(
        json.dumps(
            dict(
                verified_trials=total,
                seeds=SEEDS,
                split=["ID", "order_OOD"],
                modes=48,
                replicate=0,
                method=METHODS,
                stage="ppo200",
                transitions=2 * total,
            )
        )
    )


if __name__ == "__main__":
    replay()
