"""P1. Roll in only with the student. Privileged codes are supervised targets."""
import json
import sys
import time
import numpy as np
import optax
from flax import serialization
from common import SPLITS, note, write
from actor_transfer import Point, sources, key
from e69_specs import *
from e68_eval import simulate
from e50_eval import build, ARCHIVE, net, jax, j
from e30_train import INPUT


def alive():
    for root in (ROOT,ROOT.parent,REPO):
        if any((root/f).exists() for f in ('PAUSE','STOP')):
            raise SystemExit(8)


def collector(task):
    p = task.p

    @jax.jit
    def collect(w,est,layout,budget,keys,noise):
        n = len(layout)
        home,state = p.start(layout,budget,keys)
        init = state,p.initial_feedback(n),net.init_cache(n,p.T+1),j.zeros((n,32))

        def step(carry,t):
            s,prev,cache,z = carry
            ep = j.minimum(s.episode,K-1)
            start = (s.episode<K)&(s.step==0)
            frame = p.frame(s,budget,prev)
            h,cache = net.cached_sequence(est['params']['encoder'],est['spectral'],
                                          est['stats']['norm'],frame,cache,t)
            def update():
                # Same inference as the evaluation Base condition.
                from paired import samples, decode
                eps = noise[j.arange(n),ep,None,:]
                sample = samples(est['params'],task.kind,h,eps,16)[:,0]
                return j.where(start[:,None],decode(sample,est['stats'])[0],z)

            z = jax.lax.cond(start.any(),update,lambda:z)
            public = frame[:,:26]
            action = j.tanh(task.predict(w,public,z)[0])
            nxt,event = p.step(s,home,layout,budget,action)
            ok = j.isfinite(action).all() & j.isfinite(z).all()
            return (nxt,p.feedback(event),cache,z),(public,h,ep,start,event.valid,event.ended,ok)

        public,h,ep,start,valid,end,ok = jax.lax.scan(step,init,j.arange(p.T))[1]
        lane,t = j.nonzero(start.T,size=n*K)
        hs = h[t,lane].reshape(n,K,64)
        length = valid.sum(0)
        checks = j.stack([ok.all(),(start.sum(0)==K).all(),(end.sum(0)==K).all(),
                          (ep[t,lane].reshape(n,K)==j.arange(K)).all(),
                          (valid==(j.arange(p.T)[:,None]<length)).all(),
                          j.isfinite(public).all(),j.isfinite(hs).all()])
        return public.swapaxes(0,1),hs,ep.T,length,checks
    return collect


def train(s,a):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and s in SEEDS
    assert digest(PROTOCOL)==digest(OUT/'registered.md')
    t,m = sources('E66',s,KINDS[a])
    task = Point(s,KINDS[a],t,m)
    d = folder(s,a)
    d.mkdir(parents=True,exist_ok=True)
    source = digest(REPO/'studies/families/e69_train.py')
    receipt = dict(teacher=digest(t),student=digest(m),protocol=digest(PROTOCOL),source=source,
                   specs=digest(REPO/'studies/families/e69_specs.py'),
                   simulator=digest(REPO/'studies/families/e50_eval.py'),archive=digest(ARCHIVE))
    ids = np.asarray(json.loads((INPUT/'split.json').read_text())['train'])
    assert ids.shape==(648,) and len(np.unique(ids))==648
    with np.load(ARCHIVE) as data:
        valid_mask = data["valid"].astype(bool)
        assert np.array_equal(valid_mask,np.arange(K*H)[None,:]<valid_mask.sum(1)[:,None])
        train_scene = tuple(j.asarray(data[k][ids]) for k in ('layout','budget','seeds'))
        known = {v.tobytes() for v in data['layout']}
    np.testing.assert_allclose(task.archive[1][:648],task.encode(task.p.context(train_scene[0])),atol=1e-5)
    collect = collector(task)
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adam(.0003))

    def loss(w,ar,i,lam):
        obs,target,history,ep,length = ar
        u,v = jax.random.split(key(s,i))
        ix = jax.random.randint(u,(64,),0,len(length))
        st = jax.random.randint(v,(64,),0,length[ix])
        o,z,h = obs[ix,st],target[ix],history[ix,ep[ix,st]]
        z1,z2 = task.draw(h,key(s,i+30000)),task.draw(h,key(s,i+60000))
        kl,mse = task.errors(w,o,z,z1)
        def delta(actor):
            def act(code):
                return j.tanh(task.predict(actor,o,code)[0])
            return act(z1)-act(z2)
        ds,dt = delta(w),delta(task.original)
        norm2 = lambda x:j.square(x).sum(-1).mean()
        rel = norm2(ds-dt)
        return kl+lam*rel,j.stack([kl,mse,rel,norm2(ds),norm2(dt)])

    @jax.jit
    def block(w,state,ar,start,lam):
        def update(carry,i):
            w,state = carry
            (obj,metrics),g = jax.value_and_grad(loss,has_aux=True)(w,ar,i,lam)
            u,state = tx.update(g,state,w)
            return (optax.apply_updates(w,u),state),(obj,metrics)
        return jax.lax.scan(update,(w,state),start+j.arange(100))

    @jax.jit
    def valid(w,ar):
        return jax.lax.map(lambda i:loss(w,ar,i,0.)[1],90000+j.arange(8)).mean(0)

    val = tuple(x[648:] for x in task.archive)
    metrics = ('kl','action_mse','relation_error','student_delta_sq','teacher_delta_sq')
    def values(prefix,x):
        x = np.asarray(x)
        assert np.isfinite(x).all()
        return {prefix+'/'+name:float(v) for name,v in zip(metrics,x)}

    actors = {}
    for arm in ARMS:
        alive()
        path = d/(arm+'.msgpack')
        meta = path.with_suffix('.json')
        if meta.exists():
            info = json.loads(meta.read_text())
            assert all(info[k]==v for k,v in receipt.items()) and digest(path)==info['sha']
            actors[arm] = serialization.from_bytes(task.original,path.read_bytes())
            continue
        w = task.original
        state = tx.init(w)
        lam = 5. if arm in ('Relation','Both') else 0.
        online = arm in ('OnPolicy','Both')
        rows = [{'train/updates':0,**values('val',valid(w,val))}]
        assert rows[0]['val/relation_error']<1e-9
        note('start',s,a,arm,rows[0])
        counts = []
        for r in range(0 if arm=='Frozen' else 4):
            alive()
            tick = time.monotonic()
            sl = slice(162*r,162*(r+1))
            ar = tuple(x[sl] for x in task.archive)
            if online:
                eps = jax.random.normal(key(s,200000+r),(162,K,32))
                o,h,ep,length,checks = collect(w,task.est,*(x[sl] for x in train_scene),eps)
                assert np.asarray(checks).all(),checks
                np.testing.assert_allclose(o[:,0],ar[0][:,0],atol=1e-4)
                np.testing.assert_allclose(h[:,0],ar[2][:,0],atol=2e-4)
                ar = (o,ar[1],h,ep,length)
            counts.append(int(ar[-1].sum()))
            for i in range(1000*r,1000*(r+1),100):
                (w,state),(obj,v) = block(w,state,ar,j.int32(i),j.float32(lam))
                row = {'train/updates':i+100,'train/loss':float(obj.mean()),
                       'train/fresh_steps':sum(counts) if online else 0,
                       **values('train',v.mean(0)),**values('val',valid(w,val))}
                rows.append(row)
            ck = d/f'{arm}-round{r+1}.msgpack'
            ck.write_bytes(serialization.to_bytes(w))
            write(ck.with_suffix('.json'),round=r+1,ids=ids[sl].tolist(),transitions=counts[-1],
                  sha=digest(ck),rows=rows[-10:],**receipt)
            note('round',arm,r+1,'seconds',round(time.monotonic()-tick,1),counts[-1],rows[-1])
        path.write_bytes(serialization.to_bytes(w))
        write(meta,arm=arm,seed=s,estimator=a,steps=rows[-1]['train/updates'],rows=rows,
              counts=counts,online=online,lam=lam,sha=digest(path),**receipt)
        actors[arm] = w
    run = build(task.p,task.cfg,a)
    for i,sp in enumerate(SPLITS):
        scene = tuple(map(j.asarray,task.p.scenarios(ES,11+i,N,sp)))
        new = {v.tobytes() for v in np.asarray(scene[0])}
        assert len(new)==N and known.isdisjoint(new)
        known.update(new)
        noise = jax.random.normal(key(ES,20+i),(N,K+1,32))
        offsets,gains = shifts(sp)
        for arm,w in actors.items():
            target = raw(s,a,arm,sp)
            if target.exists():
                continue
            data = []
            for mode in range(2):
                alive()
                tick = time.monotonic()
                res,_,pick = simulate(run,{'actor':w},task.est,scene,noise,offsets,gains,mode)
                if not mode:
                    first = np.where(res['reward'],np.arange(K),K).min(1)
                expected = np.broadcast_to(np.arange(K),(N,K))
                np.testing.assert_array_equal(pick,np.minimum(first[:,None],expected) if mode else expected)
                data.append(res)
                note('eval',s,a,sp,arm,MODES[mode],'seconds',round(time.monotonic()-tick,1))
            write(target,**{k:np.stack([v[k] for v in data]) for k in data[0]},
                  layout=scene[0],budget=scene[1],keys=scene[2],innovations=noise,
                  offsets=offsets,gains=gains,methods=MODES,arm=arm,seed=s,eval_seed=ES,split=sp,
                  actor=digest(d/(arm+'.msgpack')),**receipt)


if __name__=='__main__':
    train(int(sys.argv[1])%100,sys.argv[2])
