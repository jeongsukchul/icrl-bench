"""Linear decoding from frozen z using single-rule tasks, without spatial inputs."""

from pathlib import Path

import numpy as np
from report_xland_teacher import write

from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import data
from icrl_bench.learners.ppo.xland import Context


def main():
    rows = []
    for dim in (32, 64):
        root = Path(f"runs/xland_z{dim}")
        for seed in (42, 43, 44):
            par = restored(root / "teacher" / str(seed) / "policy-920.msgpack")["params"]["context"]

            def encode(split):
                t = data(root, split)
                idx = np.asarray((t.rules[:, :, 0] != 0).sum(1) == 1)
                g, r = t.goal[idx], t.rules[idx]
                assert (r[:, 0, 0] > 0).all()
                z = np.asarray(Context(dim).apply({"params": par}, g, r), dtype=float)
                return np.c_[np.ones(len(z)), z], np.asarray(r[:, 0, 1:3])

            X, y = encode("train")
            V, v = encode("ID")
            pred = []
            prior = []
            for j in (0, 1):
                Y = np.eye(16)[y[:, j]]
                W = np.linalg.solve(X.T @ X + np.eye(dim + 1), X.T @ Y)
                pred.append((V @ W).argmax(1))
                prior.append(Y.sum(0).argmax())
            ok = np.stack(pred, axis=1) == v
            rows.append(
                dict(
                    dim=dim,
                    seed=seed,
                    n=len(v),
                    shape=ok[:, 0].mean(),
                    color=ok[:, 1].mean(),
                    joint=ok.all(1).mean(),
                    prior=(prior == v).all(1).mean(),
                )
            )
            print(rows[-1])
    write(Path("runs/xland_teacher/linear_probe.csv"), rows)


if __name__ == "__main__":
    main()
