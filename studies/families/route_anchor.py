"""E121. The policy sees a single native draw and a write-once public y.
Shadow estimates read identical data and never reach the control inputs.
"""
import sys
import time
import numpy as np
from prefix_spec import ROOT, REPO, SEEDS, SPLITS, out, modeldir, raw, digest, write, note
import route_memory as previous

E = 121
D = out(E)
SPEC = REPO / "research/protocols/20261220_route_anchor.md"
KINDS = previous.KINDS
ARMS = previous.ARMS + ("FirstFM", "FirstGaussian")
N = 8

def check():
    previous.check()
    assert digest(SPEC) == digest(D / 'registered.md')

def run(seed):
    import jax
    import jax.numpy as j
    from control_run import Deploy, Controller, features, params, Game, load_model
    from prefix_model import append, encode
    from route_memory_report import load

    check()
    assert seed in SEEDS and jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    game = Game(81, seed)
    frozen = {k: load_model(modeldir(81, seed) / f'Fit{k}Full.msgpack') for k in KINDS}
    frozen['actor'] = params(93, seed, 'Adapt')
    nets = {k: Deploy(game, k).base.est for k in KINDS}

    class Anchor(Deploy):
        route_trace = True
        def init(self, n):
            mem, num, last, _ = super().init(n)
            return (j.zeros((*mem.shape[:2], 128)), num, last, j.zeros((n, 5+4*N)),
                    j.zeros(n, bool), j.zeros(n))

        def act(self, p, state, q, rng, ep, mode):
            mem, num, last, saved, found, anchor = state
            def sample(_):
                key, _ = jax.random.split(rng)
                shadow = jax.random.fold_in(key, 121)
                eps = jax.random.normal(key, (len(q), 1, 4))
                draws = jax.random.normal(shadow, (len(q), N, 4))
                valid = j.arange(self.length)[None] < num[:, None]
                chunks = j.split(mem, 4, axis=2)
                z = nets[self.kind].apply(p[self.kind]['est'], chunks[2*KINDS.index(self.kind)],
                                           valid, key, 1, noise=eps)[:, 0]
                gate = jax.nn.one_hot(j.argmax(z[:, :3], axis=1), 3)
                y = j.where(found, anchor, z[:, 3])
                probes = [nets[k].apply(p[k]['est'], chunks[2*i+a], valid, shadow, N,
                                        noise=draws)[:, :, 3]
                          for i, k in enumerate(KINDS) for a in (0, 1)]
                return j.concatenate([gate, y[:, None], z[:, 3:4], *probes], axis=1)
            trace = jax.lax.cond(last == ep, lambda _: saved, sample, None)
            a = Controller(self.e).apply(p['actor'], features(self.e, q, trace[:, :4]))
            return a, trace

        def update(self, p, state, ep, x, valid, success, z):
            mem, num, _, _, found, anchor = state
            assert x.shape[1] == 14
            hit = valid & (x[:, -1] > 0)
            masked = x.at[:, -1].set(j.minimum(x[:, -1], 0))
            tokens = j.concatenate([encode(p[k]['estmem'], t)
                                    for k in KINDS for t in (x, masked)], axis=-1)
            mem, num = append((mem, num), tokens, valid)
            return mem, num, ep, z, found | hit, j.where(hit & ~found, x[:, -4], anchor)

    for k in KINDS:
        collect = game.make_roll(Anchor(game, k), False)
        for sid, sp in enumerate(SPLITS):
            check()
            name = 'First'+k
            path = raw(E, seed, name, sp)
            if path.exists():
                continue
            start = time.monotonic()
            ref = load(seed, 'Memory'+k, sp)
            world, starts = (game.sets[sp][v] for v in ('world', 'starts'))
            np.testing.assert_equal(world, ref['world'])
            np.testing.assert_equal(starts, ref['starts'])
            r,c,y,l,proposal,xy,passed = collect(frozen,sp,np.arange(game.n),game.k,0,game.es+sid)
            dist = np.linalg.norm(xy-np.stack([np.ones(game.n),world[:,1]],-1)[:,None],axis=-1)
            write(path,seed=seed,method=name,eval_seed=game.es,split=sp,protocol=digest(SPEC),
                  reward=r,success=y,length=l,cost=c,budget=np.zeros(game.n),world=world,starts=starts,
                  z=proposal[:,:,:4],proposed_y=proposal[:,:,4],passed=passed,final_xy=xy,distance=dist,
                  probe=proposal[:,:,5:].reshape(game.n,game.k,2,2,N),seconds=time.monotonic()-start)
            note(seed,name,sp,r.sum(1).mean(),c.mean(),time.monotonic()-start)
if __name__ == '__main__':
    run(int(sys.argv[1]))
