"""E211. Reconstruct the public prefix once, replay actions in the same world."""
import json
import sys
import time
from hashlib import sha256

import numpy as np
from parity_spec import (METHODS, REPO, SEEDS, check, digest, evaluation_seed,
                         modeldir, note, out, plan_for, raw, write)

E, BASE, OLD = 211, 189, 203
A = 'ASTEROID'
DONORS = tuple(m for m in METHODS if m != A)
SPLITS = ('ID', 'OOD')
PLAN = REPO / 'research/protocols/20261221_cross_success.md'
ES = evaluation_seed(BASE)
N, K, H = 256, 20, 75
FIELDS = ('reward', 'success', 'length', 'cost')


def cell(seed, donor, student, split):
    return raw(OLD, seed, student, split) if donor == A else raw(E, seed, donor+'To'+student, split)


def guard():
    check(BASE)
    cfg = json.loads((out(E)/'manifest.json').read_text())
    assert digest(PLAN) == digest(out(E)/'registered.md') == cfg['protocol']
    return cfg


def original(i, seed, method, split):
    path = raw(i, seed, method, split)
    assert digest(path) == json.loads((out(i)/'check.json').read_text())['sha256'][path.name]
    with np.load(path) as file:
        data = dict(file)
    assert data['seed'] == seed and data['method'] == method and data['split'] == split
    assert data['eval_seed'] == ES
    return data


def prefix(hit):
    return hit.cumsum(1) == hit.astype(int)


def stamp(tape):
    return np.array([sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in tape])


def run(seed, student, collect):
    import jax
    import jax.numpy as j
    from parity_run import Matched, load_model
    from parity_world import make

    class Trace(Matched):
        attempt_trace = True

        def act(self, p, state, q, rng, ep, mode):
            action, _ = super().act(p, state, q, rng, ep, mode)
            return action, j.zeros((len(q), 1))

    class Replay(Matched):
        attempt_trace = True

        def init(self, n):
            return super().init(n), j.full(n, K), j.int32(0)

        def act(self, params, state, q, rng, ep, mode):
            mem, first, tick = state
            p, tape = params
            after = ep > first
            # The model sees only its own public memory and query.
            def branch():
                return super(Replay, self).act(p, mem, q, rng, ep, mode)[0]
            old = tape[:, tick]
            a = jax.lax.cond(after.any(), branch, lambda: old)
            return j.where(after[:, None], a, old), after[:, None].astype(j.float32)

        def update(self, params, state, ep, x, live, hit, proposal):
            mem, first, tick = state
            mem = super().update(params[0], mem, ep, x, live, hit, proposal)
            return mem, j.where(live & hit, j.minimum(first, ep), first), tick+1

    cfg = guard()
    assert seed in SEEDS and student in METHODS and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    path = modeldir(BASE, seed)/(student+'.msgpack')
    assert digest(path) == cfg['weights'][f'{seed}/{student}']
    g = make(BASE, seed)
    p = load_model(path, plan_for(BASE))
    roll = g.make_roll((Trace if collect else Replay)(g, student), False)
    for donor in ([student] if collect else DONORS):
        for split in SPLITS:
            path = cell(seed, donor, student, split)
            if path.exists():
                continue
            ref = original(BASE, seed, donor, split)
            common = prefix(ref['success'])
            start = time.monotonic()
            if not collect:
                with np.load(cell(seed, donor, donor, split)) as file:
                    actions = file['actions']
                    expected = file['stamp']
                assert actions.shape == (N, K, H, 2) and not actions[~common].any()
            blocks = []
            for u in (0, 128):
                par = p if collect else (p, actions[u:u+128].reshape(128, K*H, 2))
                blocks.append(roll(par, split, np.arange(u, u+128), K, 0, ES+u))
            r, c, y, length, after, tok = map(np.concatenate, zip(*blocks))
            if not collect:
                np.testing.assert_array_equal(~after[:, :, 0].astype(bool), common)
            np.testing.assert_array_equal(prefix(y), common)
            tok[~common] = 0
            hashes = stamp(tok)
            if not collect:
                np.testing.assert_array_equal(hashes, expected)
            vals = dict(reward=r, success=y, length=length, cost=c)
            for field in FIELDS:
                sel = slice(None) if collect else common
                np.testing.assert_array_equal(vals[field][sel], ref[field][sel])
            for key in ('world','starts'):
                np.testing.assert_array_equal(ref[key], g.sets[split][key])
            # HiddenRoute public query has seven coordinates followed by the two actions.
            assert tok.shape == (N, K, H, 14)
            write(path, seed=seed, donor=donor, method=student, eval_seed=ES, split=split,
                  protocol=cfg['protocol'], common=common, stamp=hashes,
                  seconds=time.monotonic()-start, **vals,
                  **{key: ref[key] for key in ('budget','world','starts')},
                  **({'actions': tok[...,7:9]} if collect else {}))
            note('saved', path.name, round(time.monotonic()-start, 2))


if __name__ == '__main__':
    phase, method = sys.argv[2:]
    assert phase in ('collect','replay')
    assert phase != 'collect' or method in DONORS
    run(int(sys.argv[1]) % 100, method, phase == 'collect')
