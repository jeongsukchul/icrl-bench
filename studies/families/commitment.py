"""Evaluate frozen E59/60 one-sample actors. Only the proposal path changes."""
from functools import partial
import json
import sys
import time

from common import ROOT, SPLITS, note, write
from belief_specs import SEEDS, SPECS, base, es, raw
from reuse_spec import sha

SOURCE = {'E63':'E59', 'E64':'E60'}
BLOCK = {'E63':75, 'E64':81}
KINDS = ('Gaussian','FM')
VARIANTS = ('Base','Z','Block','BlockZ')


def protocol(e):
    return ROOT/'reports'/e/'registered.md'


def weights(e,s,name):
    path = base(SOURCE[e],s)/(name+'.msgpack')
    meta = json.loads(path.with_suffix('.json').read_text())
    assert meta['sha']==sha(path) and meta['protocol']==sha(protocol(SOURCE[e]))
    assert meta['steps']==(4000 if name.endswith('1') else 2000)
    return path


def ready(e,s,kind):
    return all(raw(SOURCE[e],s,kind+'1',sp).exists() for sp in SPLITS)


def done(e,s,kind):
    return all(raw(e,s,kind+v,sp).exists() for sp in SPLITS for v in VARIANTS)


class Controller:
    def __init__(self,e,s,kind):
        import jax
        import jax.numpy as j
        from flax.serialization import msgpack_restore
        from belief_net import Model, Student
        self.e,self.s,self.kind = e,s,kind
        self.d,self.actions = SPECS[SOURCE[e]][5:7]
        self.continuous = e=='E63'
        self.net = Model(kind,self.d)
        self.actor = Student(self.actions,self.continuous)
        paths = [weights(e,s,m) for m in (kind+'1',kind)]
        self.hashes = [sha(p) for p in paths]
        self.params = tuple(msgpack_restore(p.read_bytes()) for p in paths)
        # Two independent draws at the common, empty initial history.
        n = 256
        length = SPECS[SOURCE[e]][4]+20
        x = j.zeros((n,length,32 if self.continuous else 64))
        mask = j.zeros((n,length),bool)
        key = jax.random.PRNGKey(es(SOURCE[e])+9000)
        z = self.net.apply(self.params[1],x,mask,key,2,method=self.net.draw)
        self.variance = float(j.mean((z[:,0]-z[:,1])**2)/2.)

    def initial(self,n):
        import jax.numpy as j
        zero = j.zeros((n,1,self.d))
        return zero,zero,j.zeros(n,bool)

    def select(self,params,x,mask,q,key,cache,step):
        import jax
        import jax.numpy as j
        actor,est,block,hold = params
        prev,saved,found = cache
        rk,ak = jax.random.split(key)
        fresh = jax.random.normal(rk,(1,len(x),self.d)).swapaxes(0,1)
        refresh = j.broadcast_to((~block) | (step % BLOCK[self.e] == 0),found.shape)
        noise = j.where(refresh[:,None,None],fresh,prev)
        draw = self.net.apply(est,x,mask,rk,1,noise=noise,method=self.net.draw)
        locked = found & hold
        z = j.where(locked[:,None,None],saved,draw)
        logits = self.actor.apply(actor,x,mask,q,z)
        action = logits if self.continuous else jax.random.categorical(ak,logits)
        return action,(noise,z,locked,refresh)

    @staticmethod
    def observe(cache,proposal,reward,valid,ended):
        import jax.numpy as j
        prev,saved,found = cache
        noise,z,locked,refresh = proposal
        hit = valid & ended & (reward>0) & ~found
        keep = j.where(hit[:,None,None],z,saved)
        noise = j.where(valid[:,None,None],noise,prev)
        trace = j.stack((valid & locked,valid & ~locked & refresh),axis=-1).astype(j.int32)
        return (noise,keep,found | hit),trace

    def cases(self,save):
        import jax.numpy as j
        for v in VARIANTS:
            flags = j.asarray(v.startswith('Block')),j.asarray(v.endswith('Z'))
            for i,sp in enumerate(SPLITS):
                if raw(self.e,self.s,self.kind+v,sp).exists():
                    continue
                self.start = time.monotonic()
                yield i,sp,(*self.params,*flags),partial(save,v)

    def save(self,v,sp,**data):
        import numpy as np
        e,s,m = self.e,self.s,self.kind+v
        r = data['reward']
        assert r.shape==(256,20) and np.isfinite(r).all()
        assert np.array_equal(r>0,data['success'])
        seconds = time.monotonic()-self.start
        write(raw(e,s,m,sp),seed=s,method=m,split=sp,eval_seed=es(SOURCE[e]),
              policy_sha=self.hashes[0],estimator_sha=self.hashes[1],protocol=sha(protocol(e)),
              initial_variance=self.variance,seconds=seconds,**data)
        note(e,s,m,sp,round(seconds,2),'s',float(r.sum(1).mean()))


def run(seed,e,kind):
    import jax
    from belief_transfer import create
    assert seed in SEEDS and kind in KINDS and e in SOURCE and ready(e,seed,kind)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    note('start',e,seed,kind,jax.devices())
    game = create(SOURCE[e],seed)
    ctrl = Controller(e,seed,kind)
    game.evaluate(ctrl,ctrl.save)
    assert done(e,seed,kind)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2],sys.argv[3])
