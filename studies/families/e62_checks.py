"""CPU-only paired checks for the Alchemy E58 to E62 target swap."""
import hashlib
import numpy as np
import jax
import jax.numpy as j
from belief_games import Alchemy, teacher_path
from belief_specs import SEEDS, es
from common import ROOT


def check():
    assert es('E58') == es('E62')
    key = jax.random.PRNGKey(873)
    for seed in SEEDS:
        raw, latent = (Alchemy(e, seed) for e in ('E58', 'E62'))
        a, b = raw.train()(key), latent.train()(key)
        for i in (0, 1, 2, 4):
            np.testing.assert_array_equal(a[i], b[i])
        table = np.asarray(latent.rules)
        def mapped(x):
            matches = (np.asarray(x)[...,None,:] == np.asarray(raw.rules)).all(-1)
            assert (matches.sum(-1) == 1).all()
            return table[matches.argmax(-1)]
        np.testing.assert_array_equal(mapped(a[3]), b[3])
        np.testing.assert_array_equal(mapped(raw.exact(*a[:2], key)), latent.exact(*b[:2], key))
        axis = j.tile(j.repeat(j.arange(3), 6), (48,1))
        act = j.tile(j.arange(6), (48,3))
        hist = latent.transition(axis, act, j.arange(48)[:,None])
        z = latent.exact(hist, j.ones_like(axis, bool), key)
        np.testing.assert_array_equal(z, np.repeat(table[:,None], 8, axis=1))
        dist = np.linalg.norm(table[:,None] - table, axis=-1)
        digest = hashlib.sha256(teacher_path(seed).read_bytes()).hexdigest()
        print(seed, digest, 'min distance', dist[np.triu_indices(48,1)].min(), flush=True)


if __name__ == '__main__':
    check()
