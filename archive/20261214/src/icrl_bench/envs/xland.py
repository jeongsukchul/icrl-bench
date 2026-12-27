"""XLand task layout and rule-set loading. Simulator dependencies are optional."""

import numpy as np

from icrl_bench.tasks import XLAND

ENV = XLAND.name
K = XLAND.episodes
BLOCKS = 3
CHUNK = XLAND.horizon // BLOCKS
T = K * BLOCKS


def data(root, split):
    import jax.numpy as jnp
    from xminigrid.types import RuleSet

    with np.load(root / (split + ".npz")) as d:
        return RuleSet(
            goal=jnp.asarray(d["goals"]), rules=jnp.asarray(d["rules"]), init_tiles=jnp.asarray(d["objects"])
        )
