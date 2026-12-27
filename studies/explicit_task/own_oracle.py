"""Return of a finished history-blind arm when its estimated code is replaced by the true task code.
own_oracle.py <experiment> <seed> <arm>... Writes out/probe/E{i}-{s}-{arm}-true-{split}.npz.
Plain Z arms only (PointZ, GaussianZ, GMM4Z, FMZ): the policy reads the observation and z, nothing else."""
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ["OWN_OUT"])


def main(i, s, arm):
    import jax.numpy as j
    from common import write
    from own_probe import truth
    from own_run import ARMS, build
    from parity_run import Matched, load_model
    from parity_spec import evaluation_seed, plan_for
    from parity_world import make
    assert arm.split("@")[0] in ("PointZ", "GaussianZ", "GMM4Z", "FMZ"), arm
    g = make(i, s)
    p = load_model(OUT / f"models/E{i}/s{s}/{arm}/ASTEROID.msgpack", plan_for(i))
    es = evaluation_seed(i)
    batch = min(g.n, 16 if g.k * g.h > 8000 else 64 if g.k * g.h > 2500 else 128)
    for sp in ("ID", "OOD"):
        path = OUT / f"probe/E{i}-{s}-{arm}-true-{sp}.npz"
        if path.exists():
            continue
        z0 = np.asarray(g.sets[sp]["world"] if i == 194 else truth(g, sp), np.float32)  # Navigation: the code is the goal
        assert z0.shape == (g.n, g.d), (z0.shape, g.n, g.d)
        blocks = []
        for u in range(0, g.n, batch):
            ix = np.arange(u, min(u + batch, g.n))
            ag = Matched(g, ARMS[arm])
            build(g, ag, arm)
            sampled, fixed = ag.logits, j.asarray(z0[ix])[:, None]

            def logits(p, mem, mask, q, rng, sampled=sampled, ag=ag, fixed=fixed):
                z = sampled(p, mem, mask, q, rng)[1]
                assert z.shape == fixed.shape, (z.shape, fixed.shape)
                return ag.policy.apply(p["policy"], mem, mask, q, fixed), fixed
            ag.logits = logits
            blocks.append(g.make_roll(ag, False)(p, sp, ix, g.k, 0, es + u))  # a new roll per block: z0 is baked in
        r, c, y, length = (np.concatenate(x) for x in zip(*blocks))
        write(path, reward=r, cost=c, success=y, seed=s, mode="true", split=sp)
        print("return", i, s, arm, "true", sp, round(float(r.sum(-1).mean()), 4), flush=True)


if __name__ == "__main__":
    for arm in sys.argv[3:]:
        main(int(sys.argv[1]), int(sys.argv[2]), arm)
