"""Closed-loop evaluation with the E155 axis-wise rule and a fixed proposal budget."""
import sys
import jax
import jax.numpy as j
import numpy as np
from aggregation_model import summaries, get_data
from allmax_spec import (SEEDS, DIRECT, SPLITS, ROOT, ID, EVAL, N, PLAN, SOURCES, METHODS,
                         guard, raw, read, save, modeldir, note, digest, static_draws, validate)
from control_run import Controller, features, Game, params
from prefix_model import Agent
from prefix_run import load_model
from partial_agent import Partial, public
from partial_spec import PLAN as EST
from transfer_outcome_agent import Attempts
from reward_transfer import route


class AllMax(Attempts):
    def init(self, n):
        x, _, lengths, last = super().init(n)
        return x, j.zeros((n, 20, 2+5*N)), lengths, last

    def act(self, p, state, query, rng, ep, mode):
        x, trace, lengths, last = state

        def propose(_):
            if self.est is None:
                draws = p['draws'][:, ep]
                ties = j.zeros(draws.shape[:2])
            else:
                data = public(81, x, lengths, j.full((len(x),), ep), None)
                keys = jax.random.split(jax.random.fold_in(rng, p['seed']), N)
                # Only the noise varies. Keys are fresh at each episode boundary.
                def draw(k):
                    return self.est.apply(p['est'], data, 0, k)
                z = jax.vmap(draw, out_axes=1)(keys)
                gates = z[..., :3]
                ties = ((gates == gates.max(-1, keepdims=True)).sum(-1) > 1).astype(j.float32)
                draws = j.stack([gates.argmax(-1), z[..., 3]], -1)
            errors = summaries(p['net'], x, lengths, draws)[..., 0].max(-1)
            ok = errors <= .5
            idx = j.where(ok.any(1), ok.argmax(1), errors.argmin(1))
            picked = j.take_along_axis(draws, idx[:, None], axis=1)[:, 0]
            return j.concatenate([picked, draws.reshape(len(x), -1),
                                  errors.reshape(len(x), -1), ties], -1)

        pair = jax.lax.cond(ep == last, lambda _: trace[:, ep], propose, None)
        code = j.concatenate([jax.nn.one_hot(pair[:, 0].astype(int), 3), pair[:, 1:2]], 1)
        return Controller(81).apply(p['actor'], features(81, query, code)), pair


def evaluate(s):
    guard()
    assert s in SEEDS and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    g = Game(81, s)
    net, codes, _, _ = get_data(s)
    bank = codes[np.arange(len(codes)) % 128 < 112]
    assert bank.shape == (336, 2)
    actor = params(93, s, 'Adapt')
    static = g.make_roll(AllMax(g, None, 14), False)
    if s == 42:
        for sid, sp in enumerate(SPLITS):
            old = read(raw(155, s, 'AllMax', sp))
            g.sets[sp] = route(2026123155, sp)
            draws = bank[np.random.default_rng([2026124155, s, sid]).integers(len(bank), size=(256, 20, N))]
            r, c, _, l, pairs, _ = static(dict(actor=actor, net=net, draws=draws), sp,
                                          np.arange(256), 20, 0, 2026123155+sid)
            for a, b in [(pairs[..., :2], old['pair'][..., :2]), (r, old['reward']),
                         (c, old['cost']), (l, old['length'])]:
                np.testing.assert_array_equal(a, b)
            note(ID, s, sp, 'E155 TrainPrior exact replay verified')
        (ROOT/'checks/E156-replay.txt').write_text('s42 E155 AllMax ID/OOD 256 x 20 exact codes, reward, cost and length verified.\n')
    assert (ROOT/'checks/E156-replay.txt').exists()
    fixed = {}
    for sid, sp in enumerate(SPLITS):
        w = g.sets[sp] = route(EVAL, sp)
        for other in [route(v, sp) for v in (2026123147, 2026123152, 2026123155)] + [g.sets['train']]:
            assert set(map(bytes, w['world'])).isdisjoint(map(bytes, np.asarray(other['world'], 'f')))
        fixed[sp] = static_draws(bank, s, sid)
    for m in METHODS:
        direct = m in DIRECT
        if direct:
            runner = g.make_roll(Agent('DPT', g.d, g.a, True, 1500), False)
            weights = load_model(modeldir(81, s)/(m+'.msgpack'))
        elif m in SOURCES[2:]:
            runner = g.make_roll(AllMax(g, Partial(m, 4, False), 14), False)
            weights = dict(actor=actor, net=net, seed=s,
                           est=load_model(modeldir(137, s)/('Fit'+m+'.msgpack'), EST))
        else:
            runner = static
        for sid, sp in enumerate(SPLITS):
            guard()
            file = raw(ID, s, m, sp)
            if file.with_suffix('.sha').exists():
                assert read(file)['protocol'] == digest(PLAN)
                continue
            if m in fixed[sp]:
                weights = dict(actor=actor, net=net, draws=fixed[sp][m])
            r, c, hit, l, *data = runner(weights, sp, np.arange(256), 20, 0, EVAL+sid)
            assert np.array_equal(r, hit) and np.isin(c, [0, 1]).all()
            assert r.shape == (256, 20) and (l > 0).all() and (l <= 75).all()
            extra = {}
            if not direct:
                pair, tok = data
                assert np.isfinite(pair).all() and np.isfinite(tok).all()
                np.testing.assert_array_equal(tok[..., -1].sum(2), r)
                np.testing.assert_array_equal(tok[..., -3].sum(2), c)
                chosen, z, err, ties = np.split(pair, [2, 2+2*N, 2+4*N], axis=-1)
                z, err = [v.reshape(256, 20, N, 2) for v in (z, err)]
                validate(z, err, chosen)
                extra = dict(selected=chosen, draws=z, errors=err, ties=ties.astype(bool))
            save(file, reward=r, cost=c, length=l, budget=np.zeros_like(r), seed=s, method=m,
                 split=sp, eval_seed=EVAL, protocol=digest(PLAN), **g.sets[sp], **extra)
        note(ID, s, m, 'saved')


if __name__ == '__main__':
    evaluate(int(sys.argv[1]))
