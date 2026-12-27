"""Paired AR(1) innovations, with the unmodified E50 public-history simulator."""
import sys
import time
from common import SPLITS, note, write
from e68_specs import *
from e50_eval import build, Protocol, key, jax, j, T, net, restored, ARCHIVE


def simulate(run, ctrl, params, scene, noise, offsets, gains, mode):
    ep,_,start,valid,end,r,c,act,z,pick,_,sigma,ok = map(np.asarray,
        run(ctrl,params,*scene,j.asarray(noise),offsets,gains,j.int32(mode)))
    assert ok.all() and (end.sum(0)==K).all() and (start.sum(0)==K).all()
    t,lane = np.nonzero(valid)
    def agg(x):
        out = np.zeros((N,K),np.int32)
        np.add.at(out,(lane,ep[t,lane]),x[t,lane])
        return out
    def starts(x):
        return x.swapaxes(0,1)[start.T].reshape(N,K,*x.shape[2:])
    return dict(reward=agg(r),cost=agg(c),length=agg(valid),code=starts(z),
                action=starts(act),sigma=starts(sigma)), act, starts(pick)


def evaluate(seed,a):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and seed in SEEDS
    assert digest(PROTOCOL)==digest(OUT/'registered.md')
    net.configure_paper_model()
    path = model(seed,a)/'model.msgpack'
    ck = teacher(seed)/'policy.msgpack'
    cfg = T.TaskSettings(**json.loads((ck.parent/'fit.json').read_text())['settings'])
    params = restored(path)
    p = Protocol('darkpoint',K,H)
    run = build(p,cfg,a)
    with np.load(ARCHIVE) as train:
        known = {v.tobytes() for v in train['layout']}
    for sp in SPLITS:
        for old in (ROOT/f'raw/E49-42-fm-{sp}.npz', archived(42,'fm',sp,'Mix')):
            with np.load(old) as data:
                known.update(v.tobytes() for v in data['layout'])
    scenarios = {}
    for i,sp in enumerate(SPLITS):
        scene = tuple(map(j.asarray,p.scenarios(ES,11+i,N,sp)))
        new = {v.tobytes() for v in np.asarray(scene[0])}
        assert len(new)==N and known.isdisjoint(new)
        known.update(new)
        scenarios[sp] = scene, np.asarray(jax.random.normal(key(ES,20+i),(N,K+1,32)))
    for kind in ACTORS:
        w = actor(seed,a,kind)
        meta = json.loads(w.with_suffix('.json').read_text())
        assert digest(w)==meta['sha'] and digest(ck)==meta['teacher_sha']
        assert digest(path)==meta['estimator_sha'] and meta['steps']==(0 if kind=='Frozen' else 4000)
        ctrl = {'actor':restored(w)}
        if kind=='Frozen':
            jax.tree.map(np.testing.assert_array_equal,ctrl['actor'],restored(ck)['actor'])
        for sp in reversed(SPLITS):
            target = raw(seed,a,kind,sp)
            if target.exists():
                continue
            scene,xi = scenarios[sp]
            offsets,gains = shifts(sp)
            layout,budget,keys = scene
            results = []
            for name,rho in RHOS.items():
                if any((r/f).exists() for r in (ROOT,ROOT.parent,REPO) for f in ('STOP','PAUSE')):
                    raise SystemExit(8)
                tick = time.monotonic()
                note('E68',seed,a,kind,sp,name)
                # Mode 1 indexes the hit innovation directly (rho=1).
                noise = xi if rho in (0,1) else coupled(xi,first,rho)
                data,actions,pick = simulate(run,ctrl,params,scene,noise,offsets,gains,int(rho==1))
                if name=='Base':
                    first = first_hit(data['reward'])
                    ref = actions.copy()
                    stop = (data['length']*(np.arange(K)<=first[:,None])).sum(1)
                    prefix = np.arange(p.T)[:,None]<stop[None,:]
                assert np.array_equal(first_hit(data['reward']),first)
                np.testing.assert_array_equal(actions[prefix],ref[prefix])
                expected = np.broadcast_to(np.arange(K),(N,K))
                if rho==1:
                    expected = np.minimum(first[:,None],expected)
                    np.testing.assert_array_equal(xi[np.arange(N)[:,None],expected],coupled(xi,first,1)[:,:K])
                np.testing.assert_array_equal(pick,expected)
                results.append(data)
                note('seconds', round(time.monotonic()-tick,1))
            x = features(first,results[0]['length'],results[0]['cost'],np.asarray(budget))
            choose = decisions(first,x,json.loads(GATE.read_text())['coef'])
            for use in choose:
                results.append({k:np.where(use.reshape((N,)+(1,)*(v.ndim-1)),results[1][k],v)
                                for k,v in results[0].items()})
            write(target,**{k:np.stack([d[k] for d in results]) for k in results[0]},
                  methods=MODES,layout=layout,budget=budget,keys=keys,offsets=offsets,gains=gains,
                  innovations=xi,choose=choose,gate=digest(GATE),seed=seed,eval_seed=ES,split=sp,
                  actor=digest(w),student=digest(path),teacher=digest(ck),protocol=digest(PROTOCOL),
                  source=digest(REPO/'studies/families/e68_eval.py'),
                  specs=digest(REPO/'studies/families/e68_specs.py'),
                  simulator=digest(REPO/'studies/families/e50_eval.py'))
            note('saved',target)


if __name__=='__main__':
    evaluate(int(sys.argv[1])%100,sys.argv[2])
