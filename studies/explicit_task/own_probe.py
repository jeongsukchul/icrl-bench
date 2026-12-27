"""Diagnostics on the FM arm trained on its own rollouts (own_run.py). No training.

A. Return when the policy's latent input is: one flow sample (as trained), the mean of 32 flow samples, or zero.
B. Along the student's own rollouts on the evaluation worlds, at the start of every episode: 64 flow samples from
   the history so far. Error of one sample and of the sample mean against the true task code, sample spread, and
   two shape statistics that separate a multimodal sample cloud from a Gaussian one of the same covariance.
"""
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ["OWN_OUT"])
S = 64


def truth(g, sp):
    e, w = g.e, g.sets[sp]["world"]
    if e == 80:
        return w.reshape(len(w), 18) / 1.5
    if e == 81:  # route one-hot and height, from the split's own worlds: E189 replaces the OOD worlds by the ID ones
        return np.c_[np.eye(3)[w[:, 0].astype(int)], w[:, 1]].astype("f")  # with another gain, which is not in the code
    if e in (83, 84, 85):
        return w * 2 / (int(g.name[4:]) - 1) - 1
    return g.env[sp].z


def shape(z):
    """z: (n, S, d). Bimodality coefficient on the first principal axis, and how far the sample mean lies from
    its nearest sample relative to the typical nearest-neighbour distance among samples."""
    c = z - z.mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    u = np.einsum("nsd,nd->ns", c, vt[:, 0])
    sd = u.std(1) + 1e-12
    skew = ((u / sd[:, None]) ** 3).mean(1)
    kurt = ((u / sd[:, None]) ** 4).mean(1)
    bc = (skew**2 + 1) / kurt
    dist = np.linalg.norm(z[:, :, None] - z[:, None], axis=-1)
    dist[:, np.arange(z.shape[1]), np.arange(z.shape[1])] = np.inf
    hole = np.linalg.norm(c, axis=-1).min(1) / (np.median(dist.min(2), axis=1) + 1e-12)
    return bc, hole


def main(i, s):
    import jax
    import jax.numpy as j
    from common import write
    from parity_run import Matched, load_model
    from parity_spec import evaluation_seed, plan_for
    from parity_world import make
    from prefix_model import encode
    g = make(i, s)
    p = load_model(OUT / f"models/E{i}/s{s}/FMOwn/ASTEROID.msgpack", plan_for(i))
    es = evaluation_seed(i)
    (OUT / "probe").mkdir(exist_ok=True)

    class Mode(Matched):
        zmode = "one"

        def logits(self, p, mem, mask, q, rng):
            n = len(q)
            if self.zmode == "zero":
                z = j.zeros((n, 1, self.d))
            else:
                count = 32 if self.zmode == "mean" else 1
                z = self.est.apply(p["est"], mem, mask, rng, noise=jax.random.normal(rng, (n, count, self.d)))
                z = jax.lax.stop_gradient(z.mean(1, keepdims=True))
            return self.policy.apply(p["policy"], mem, mask, q, z), z

    batch = min(g.n, 16 if g.k * g.h > 8000 else 64 if g.k * g.h > 2500 else 128)
    for mode in ("one", "mean", "zero"):
        ag = Mode(g, "FM")
        ag.zmode = mode
        roll = g.make_roll(ag, False)
        for sp in ("ID", "OOD"):
            path = OUT / f"probe/E{i}-{s}-{mode}-{sp}.npz"
            if path.exists():
                continue
            blocks = [roll(p, sp, np.arange(u, min(u + batch, g.n)), g.k, 0, es + u) for u in range(0, g.n, batch)]
            r, c, y, length = (np.concatenate(x) for x in zip(*blocks))
            write(path, reward=r, cost=c, success=y, seed=s, mode=mode, split=sp)
            print("return", i, s, mode, sp, round(float(r.sum(-1).mean()), 4), flush=True)

    ag = Matched(g, "FM")
    roll = g.make_roll(ag, True)
    L, k, h = g.k * g.h, g.k, g.h

    @jax.jit
    def draw(x, count, rng):
        mem = encode(p["polmem"], x)
        mask = j.arange(L)[None] < count[:, None]
        return ag.est.apply(p["est"], mem, mask, rng, noise=jax.random.normal(rng, (len(x), S, g.d)))

    for sp in ("ID", "OOD"):
        path = OUT / f"probe/E{i}-{s}-history-{sp}.npz"
        if path.exists():
            continue
        z0 = np.asarray(truth(g, sp), np.float32)
        rows = {a: [] for a in ("one", "mean", "spread", "bc", "hole", "tokens", "gauss_bc", "gauss_hole")}
        rng = np.random.default_rng([s, i, 7])
        for u in range(0, g.n, batch):
            ix = np.arange(u, min(u + batch, g.n))
            x, _, _, v = roll(p, sp, ix, k, 0, es + u)  # every episode played by the student
            x = np.asarray(x, np.float32)
            v = np.asarray(v, bool)
            packed = np.zeros((len(ix), L, x.shape[-1]), np.float32)
            for n in range(len(ix)):
                packed[n, : v[n].sum()] = x[n, v[n]]
            out = {a: [] for a in rows}
            for ep in range(k + 1):
                count = v[:, : ep * h].sum(1)
                z = np.asarray(draw(j.asarray(packed), j.asarray(count), jax.random.PRNGKey(1000 * ep + u + s)))
                err = np.sqrt(((z - z0[ix, None]) ** 2).mean(-1))
                bc, hole = shape(z)
                cov = np.einsum("nsd,nse->nde", z - z.mean(1, keepdims=True), z - z.mean(1, keepdims=True)) / S
                val, vec = np.linalg.eigh(cov)  # Gaussian reference with the same mean and covariance
                root = vec * np.sqrt(val.clip(0))[:, None]
                ref = z.mean(1, keepdims=True) + np.einsum("nde,nse->nsd", root, rng.standard_normal(z.shape))
                gbc, ghole = shape(ref)
                for a, val in zip(rows, (err.mean(1), np.sqrt(((z.mean(1) - z0[ix]) ** 2).mean(-1)), z.std(1).mean(-1), bc, hole,
                                         count, gbc, ghole)):
                    out[a].append(val)
            for a in rows:
                rows[a].append(np.stack(out[a], 1))
        write(path, **{a: np.concatenate(v) for a, v in rows.items()}, seed=s, split=sp, samples=S)
        d = {a: np.concatenate(v) for a, v in rows.items()}
        print("history", i, s, sp, "one", d["one"].mean(0).round(3).tolist(), "mean", d["mean"].mean(0).round(3).tolist(), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
