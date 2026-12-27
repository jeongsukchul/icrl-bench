"""Estimator error against the true code along the student's own rollouts, by completed episodes.
own_err.py <experiment> <seed> <arm>... Writes out/probe/E{i}-{s}-{arm}-errdim-{split}.npz. Uses 16 samples per history."""
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ["OWN_OUT"])
S = 16


def main(i, s, arm):
    import jax
    import jax.numpy as j
    from common import write
    from own_probe import truth
    from own_run import ARMS, build
    from parity_run import Matched, load_model
    from parity_spec import evaluation_seed, plan_for
    from parity_world import make
    from prefix_model import encode
    g = make(i, s)
    p = load_model(OUT / f"models/E{i}/s{s}/{arm}/ASTEROID.msgpack", plan_for(i))
    es = evaluation_seed(i)
    ag = Matched(g, ARMS[arm])
    build(g, ag, arm)
    roll = g.make_roll(ag, True)
    L, k, h = g.k * g.h, g.k, g.h
    batch = min(g.n, 16 if L > 8000 else 64 if L > 2500 else 128)

    @jax.jit
    def draw(x, count, rng):
        mem = encode(p["polmem"], x)
        mask = j.arange(L)[None] < count[:, None]
        if ag.kind == "GMM4":
            return j.concatenate([ag.est.apply(p["est"], mem, mask, jax.random.fold_in(rng, c)) for c in range(S)], 1)
        start = 0. if arm.startswith("FMFix") else 1.
        return ag.est.apply(p["est"], mem, mask, rng, noise=start * jax.random.normal(rng, (len(x), S, g.d)))

    for sp in ("ID", "OOD"):
        path = OUT / f"probe/E{i}-{s}-{arm}-errdim-{sp}.npz"
        if path.exists():
            continue
        z0 = np.asarray(truth(g, sp), np.float32)
        rows = {a: [] for a in ("one", "mean", "spread", "dim_one", "dim_mean")}
        for u in range(0, g.n, batch):
            ix = np.arange(u, min(u + batch, g.n))
            x, _, _, v = roll(p, sp, ix, k, 0, es + u)
            x, v = np.asarray(x, np.float32), np.asarray(v, bool)
            packed = np.zeros((len(ix), L, x.shape[-1]), np.float32)
            for n in range(len(ix)):
                packed[n, : v[n].sum()] = x[n, v[n]]
            out = {a: [] for a in rows}
            for ep in range(k + 1):
                count = v[:, : ep * h].sum(1)
                z = np.asarray(draw(j.asarray(packed), j.asarray(count), jax.random.PRNGKey(1000 * ep + u + s)))[:, :, : g.d]
                out["one"].append(np.sqrt(((z - z0[ix, None]) ** 2).mean(-1)).mean(1))
                out["mean"].append(np.sqrt(((z.mean(1) - z0[ix]) ** 2).mean(-1)))
                out["spread"].append(z.std(1).mean(-1))
                out["dim_one"].append(((z - z0[ix, None]) ** 2).mean(1))  # squared error per code dimension
                out["dim_mean"].append((z.mean(1) - z0[ix]) ** 2)
            for a in rows:
                rows[a].append(np.stack(out[a], 1))
        d = {a: np.concatenate(v) for a, v in rows.items()}
        write(path, **d, seed=s, split=sp, samples=S)
        print("err", i, s, arm, sp, "one", d["one"].mean(0).round(3)[[0, 1, 5, 10, -1]].tolist(), "spread", d["spread"].mean(0).round(3)[[0, 1, 5, 10, -1]].tolist(), flush=True)


if __name__ == "__main__":
    for arm in sys.argv[3:]:
        main(int(sys.argv[1]), int(sys.argv[2]), arm)
