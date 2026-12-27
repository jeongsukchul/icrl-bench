"""Return of a finished own-rollout arm with its sampled code (as trained) and with the code replaced by zeros.
own_zero.py <experiment> <seed> <arm>... Writes out/probe/E{i}-{s}-{arm}-{one|zero}-{split}.npz. CPU only."""
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.environ["OWN_OUT"])


def main(i, s, arm):
    import jax.numpy as j
    from common import write
    from own_run import ARMS, build
    from parity_run import Matched, load_model
    from parity_spec import evaluation_seed, plan_for
    if i == 177:
        from official_env import Alchemy
        g = Alchemy(s)
        g.schema = (np.empty((0, 83)), np.empty((0, 41)))
    else:
        from parity_world import make
        g = make(i, s)
    p = load_model(OUT / f"models/E{i}/s{s}/{arm}/ASTEROID.msgpack", plan_for(i))
    es = evaluation_seed(i)
    batch = min(g.n, 16 if g.k * g.h > 8000 else 64 if g.k * g.h > 2500 else 128)
    for mode in ("one", "zero"):
        ag = Matched(g, ARMS[arm])
        build(g, ag, arm)
        if mode == "zero" and hasattr(ag, "zero"):
            ag.zero = True
        elif mode == "zero":
            sampled = ag.logits

            def logits(p, mem, mask, q, rng, sampled=sampled, ag=ag):
                z = j.zeros_like(sampled(p, mem, mask, q, rng)[1])
                return ag.policy.apply(p["policy"], mem, mask, q, z), z
            ag.logits = logits
        roll = g.make_roll(ag, False)
        for sp in ("ID", "OOD"):
            path = OUT / f"probe/E{i}-{s}-{arm}-{mode}-{sp}.npz"
            if path.exists():
                continue
            blocks = [roll(p, sp, np.arange(u, min(u + batch, g.n)), g.k, 0, es + u) for u in range(0, g.n, batch)]
            r, c, y, length = (np.concatenate(x) for x in zip(*blocks))
            write(path, reward=r, cost=c, success=y, seed=s, mode=mode, split=sp)
            print("return", i, s, arm, mode, sp, round(float(r.sum(-1).mean()), 4), flush=True)


if __name__ == "__main__":
    for arm in sys.argv[3:]:
        main(int(sys.argv[1]), int(sys.argv[2]), arm)
