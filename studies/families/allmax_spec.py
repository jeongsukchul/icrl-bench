"""E156 common setup, including data integrity checks used outside JAX."""
from aggregation_spec import (SEEDS, DIRECT, SPLITS, ROOT, REPO, out, check, raw, digest,
                              read, save, modeldir, note, np)

ID = 156
EVAL = 2026123156
N = 32
PLAN = REPO/'research/protocols/20261220_allmax_sources.md'
SOURCES = ('Uniform', 'TrainPrior', 'Gaussian', 'GMM4', 'FM')
METHODS = (*SOURCES, *DIRECT)


def guard():
    check(137)
    assert digest(PLAN) == digest(out(ID)/'registered.md')


def static_draws(bank, s, sid):
    # Match the underlying uniform variates across the two priors.
    u = np.random.default_rng([2026124156, s, sid]).random((256, 20, N))
    v = np.random.default_rng([2026124156, s, sid, 1]).random(u.shape)
    uniform = np.stack([np.floor(3*u), 1.5*v-.75], -1).astype('f')
    return {'Uniform': uniform, 'TrainPrior': bank[(len(bank)*u).astype(int)]}


def validate(draws, errors, selected):
    assert draws.shape == errors.shape == (256, 20, N, 2)
    assert np.isin(draws[..., 0], [0, 1, 2]).all() and (np.abs(draws[..., 1]) <= 1).all()
    assert np.all((0 <= errors) & (errors <= 1)) and not errors[:, 0].any()
    ok = errors <= .5
    indices = np.where(ok.any(2), ok.argmax(2), errors.argmin(2))
    np.testing.assert_array_equal(selected, np.take_along_axis(draws, indices[:, :, None], 2)[:, :, 0])
    return indices
