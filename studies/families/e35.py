"""E35. Replay E04 frozen policies with a causal change in Gaussian residual scale."""
import sys
import jax
import jax.numpy as j
import numpy as np
from common import ROOT, SPLITS, save, note
sys.path.insert(0, str(ROOT.parent / 'transfer_interventions_1217'))
from student_eval import prepare, g, Protocol, N, K, H, key, net, sha, checkpoints

ES = 2026122435
SCHEDULES = dict(Original=(1., 1.), Adaptive=(1., .25), ExploreOnly=(1., 0.),
                 Reduced=(.5, .5), MeanCode=(0., 0.), PreHalf=(.5, 1.),
                 Quarter=(.25, .25), Yoked=(1., .25))
METHODS = [*SCHEDULES, 'SCARED']


def build(proto):
    half = jax.random.normal(jax.random.PRNGKey(g.cfg['bank_seed']), (8, 32))
    bank = j.concatenate([half, -half])
    lane = j.arange(N)

    @jax.jit
    def play(actor, model, layout, budget, seeds, rng, alpha, switch):
        select, _, ak = jax.random.split(rng, 3)
        eps = jax.random.normal(ak, (N, K, H, 2))
        choices = jax.random.randint(select, (N, K, (H+7)//8), 0, 16)
        home, state = proto.start(layout, budget, seeds)
        stats = model['stats']

        def step(carry, t):
            s, feedback, evidence, ac, cache, prev, seen = carry
            frame = proto.frame(s, budget, feedback)
            obs = proto.evidence_features(evidence)
            af = g.p.scared_frame(frame, obs, proto.action)
            hidden, ac = net.cached_sequence(actor['params'], actor['spectral'], actor['input_norm'], af, ac, t)
            h, cache = net.cached_sequence(model['params']['encoder'], model['spectral'], stats['norm'], frame, cache, t)
            ep, st = j.minimum(s.episode, K-1), j.minimum(s.step, H-1)
            refresh = (s.episode < K) & (st % 8 == 0)

            def update():
                post = j.where(switch < 0, seen, ep >= switch)
                noise = bank[None] * j.where(post, alpha[1], alpha[0])[:, None, None]
                raw = g.samples(model['params'], 'gaussian', j.concatenate((h, obs), -1), noise, g.cfg['nfe'])
                selected = g.decode(raw, stats)[0][lane, choices[lane, ep, st//8]]
                return j.where(refresh[:, None], (selected - stats['z_mean']) / stats['z_std'], prev)

            z = jax.lax.cond(refresh.any(), update, lambda: prev)
            mu, ls = net.actor_distribution(actor['params'], 'actor', j.concatenate((hidden, z), -1), primary=True)
            action = j.tanh(mu + j.exp(ls)*eps[lane, ep, st])
            nxt, ev = proto.step(s, home, layout, budget, action)
            hit = ev.valid & (ev.reward > 0)
            ok = j.isfinite(z).all() & j.isfinite(action).all() & j.all(~hit | ev.ended)
            return ((nxt, proto.feedback(ev), proto.evidence_update(evidence, ev), ac, cache, z, seen | hit),
                    (ep, ev.valid, hit, ev.cost, ev.ended, ok, action))

        init = (state, proto.initial_feedback(N), proto.evidence_start(N), net.init_cache(N, proto.T+1),
                net.init_cache(N, proto.T+1), j.zeros((N, 32)), j.zeros(N, bool))
        return jax.lax.scan(step, init, j.arange(proto.T))[1]
    return play


def verify(values):
    assert values.shape == (3, len(METHODS), N, K)
    for a, b in [('Original', 'Adaptive'), ('Original', 'ExploreOnly'), ('Reduced', 'PreHalf')]:
        left, right = (values[:, METHODS.index(m)] for m in (a, b))
        prefix = left[0].cumsum(1) - left[0] == 0
        np.testing.assert_array_equal(left[:, prefix], right[:, prefix])


def run(s):
    assert jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    assert (N, K, H) == (256, 20, 75) and s in (42, 43, 44)
    _, actor, model, digest, _ = next(prepare(s, 'student_raw'))
    _, reference, _, scared_sha, _ = next(prepare(s, 'reference'))
    _, _, _, teacher, adapter = checkpoints('raw', s)
    proto = Protocol('darkpoint', K, H)
    play, scared = build(proto), g.build(proto, 'scared')
    for stream, sp in enumerate(SPLITS, 101):
        dest = ROOT/'raw'/f'E35-{s}-{sp}.npz'
        x, b, q = proto.scenarios(ES, stream, N, sp)
        assert np.unique(np.asarray(x)[:, 0], axis=0).shape[0] == N
        if dest.exists():
            with np.load(dest) as f:
                assert f['source'] == sha(__file__) and f['sha'] == digest and f['reference'] == scared_sha
                verify(np.stack([f[k] for k in ('reward','cost','length')]))
            continue
        args = (x, b, q, key(ES, stream+100))
        scores = []
        order = np.random.default_rng(ES+stream).permutation(N)
        donor = np.empty(N, np.int32)
        donor[order] = np.roll(order, 1)
        assert (donor != np.arange(N)).all()
        prefixes = {}
        switch = np.full(N, -1, np.int32)
        for name, pair in SCHEDULES.items():
            note(s, sp, name)
            if name == 'Yoked':
                first = scores[0][0]
                switch = np.where(first.any(1), first.argmax(1)+1, K)[donor].astype(np.int32)
            *trace, actions = play(actor, model, *args, j.asarray(pair, dtype=j.float32), switch)
            scores.append(np.stack(g.summarize(trace)))
            if name in ('Original', 'Reduced'):
                hit = np.asarray(trace[2])
                mask = np.asarray(trace[1]) & ((hit.cumsum(0) - hit) == 0)
                prefixes[pair[0]] = (mask, np.asarray(actions)[mask])
            if name in ('ExploreOnly', 'Adaptive', 'PreHalf'):
                mask, original = prefixes[pair[0]]
                np.testing.assert_array_equal(np.asarray(actions)[mask], original)
            if name == 'Original' and sp == 'ID':
                old = g.build(proto, 'gaussian')(actor, model, *args, j.int32(g.off.index('sample8')))
                np.testing.assert_array_equal(np.stack(g.summarize(old)), scores[0])
                note('original evaluator reproduced exactly', s)
        note(s, sp, 'SCARED')
        scores.append(np.stack(g.summarize(scared(reference, None, *args, j.int32(0)))))
        values = np.stack(scores, 1)
        verify(values)
        r, c, length = values
        save('E35', s, sp, METHODS, r, cost=c, length=length, layout=x, budget=b, keys=q,
             K=K, H=H, source=sha(__file__), evaluator=sha(g.__file__), sha=digest,
             reference=scared_sha, teacher=teacher, adapter=adapter, scales=list(SCHEDULES.values()), donor=donor, switch=switch)


if __name__ == '__main__':
    run(int(sys.argv[1]))
