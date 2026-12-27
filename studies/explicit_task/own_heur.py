"""How much of the goal is readable from the history by a fixed rule, against the learned estimator.
own_heur.py <experiment 178|179> <seed> <arm>. Rule: the goal estimate is the mean, over the rewarded tokens seen so far,
of the two token columns that correlate best with the true goal on rewarded tokens (found on the ID split, reused on OOD).
Prints goal-dimension RMSE (code dims 0, 1) by completed episodes, for tasks with at least one rewarded token so far."""
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ["OWN_OUT"])


def main(i, s, arm):
    import jax
    import jax.numpy as j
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
    batch = min(g.n, 128)

    @jax.jit
    def draw(x, count, rng):
        mem = encode(p["polmem"], x)
        mask = j.arange(L)[None] < count[:, None]
        return ag.est.apply(p["est"], mem, mask, rng, noise=jax.random.normal(rng, (len(x), 16, g.d)))

    cols = None
    for sp in ("ID", "OOD"):
        z0 = np.asarray(truth(g, sp), np.float32)[:, :2]
        X, V = [], []
        for u in range(0, g.n, batch):
            ix = np.arange(u, min(u + batch, g.n))
            x, _, _, v = roll(p, sp, ix, k, 0, es + u)
            X.append(np.asarray(x, np.float32)); V.append(np.asarray(v, bool))
        X, V = np.concatenate(X), np.concatenate(V)          # (n, L, tok), (n, L)
        hit = V & (X[:, :, -1] > 0)                           # rewarded, valid tokens; reward is the last column
        if cols is None:
            rows = X[hit]; tgt = np.repeat(z0[:, None], L, 1)[hit]
            c = np.array([[abs(np.corrcoef(rows[:, a], tgt[:, b])[0, 1]) if rows[:, a].std() > 1e-6 else 0. for a in range(X.shape[-1])] for b in range(2)])
            cols = c.argmax(1)
            print("token width", X.shape[-1], "columns", cols.tolist(), "corr", c.max(1).round(3).tolist(), "rewarded tokens", int(hit.sum()), flush=True)
        out = []
        for ep in (1, 2, 5, 10, 20):
            seen = np.arange(L)[None] < V[:, : ep * h].sum(1)[:, None]      # packed prefix as own_err does
            packed = np.zeros_like(X); hp = np.zeros_like(hit)
            for n in range(len(X)):
                m = V[n].sum(); packed[n, :m] = X[n, V[n]]; hp[n, :m] = hit[n, V[n]]
            w = hp & seen
            any_ = w.any(1)
            heur = (packed[:, :, cols] * w[:, :, None]).sum(1) / np.maximum(w.sum(1), 1)[:, None]
            z = np.asarray(draw(j.asarray(packed), j.asarray(seen.sum(1)), jax.random.PRNGKey(ep)))[:, :, :2].mean(1)
            rm = lambda e, m: float(np.sqrt((e[m] ** 2).mean())) if m.any() else float("nan")
            out.append((ep, round(float(any_.mean()), 3), round(rm(heur - z0, any_), 3), round(rm(z - z0, any_), 3), round(rm(z - z0, ~any_), 3)))
        print("heur", i, s, arm, sp, "(episodes, frac with reward, rule RMSE, learned RMSE | reward seen, learned RMSE | none):", out, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
