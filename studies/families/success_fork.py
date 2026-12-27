"""One closed-loop donor per world. Only executed transitions enter both encoders."""
import sys
import time
import jax
import jax.numpy as j
import numpy as np
from parity_run import Matched,load_model
from parity_world import make
from success_spec import *

class Fork:
    attempt_trace=True
    def __init__(self,g,m):
        self.donor=Matched(g,'ASTEROID')
        self.student=Matched(g,m)
    def init(self,n):
        return self.donor.init(n), self.student.init(n), j.full(n,999,j.int32)
    def act(self,p,st,q,rng,ep,mode):
        x,y,first=st
        donor,_=self.donor.act(p[0],x,q,rng,ep,mode)
        after=ep>first
        def branch():
            a,_=self.student.act(p[1],y,q,rng,ep,mode)
            return j.where(after[:,None],a,donor)
        return jax.lax.cond(after.any(),branch,lambda:donor),after[:,None].astype(j.float32)
    def update(self,p,st,ep,x,valid,success,proposal):
        a,b,first=st
        return (self.donor.update(p[0],a,ep,x,valid,success,proposal),
                self.student.update(p[1],b,ep,x,valid,success,proposal),
                j.where(valid&success,j.minimum(first,ep),first))

def run(i,s,m):
    guard(i)
    assert i in FORK and s in seeds(i) and m in jobs(i)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    e=BASE[i]
    g=make(e,s)
    p=tuple(load_model(modeldir(e,s)/(name+'.msgpack'),plan_for(e)) for name in ('ASTEROID',m))
    roll=g.make_roll(Fork(g,m),False)
    for sp in SPLITS:
        path=raw(i,s,m,sp)
        if path.exists():continue
        tic=time.monotonic()
        blocks=[roll(p,sp,np.arange(u,u+128),g.k,0,es(i)+u) for u in range(0,g.n,128)]
        r,c,y,l,after,tok=[np.concatenate(x) for x in zip(*blocks)]
        mask=~after[:,:,0].astype(bool)
        np.testing.assert_array_equal(mask,y.cumsum(1)==y.astype(int))
        # First success is the last shared episode. No-success tasks stay entirely shared.
        with np.load(raw(e,s,'ASTEROID',sp)) as f:
            for name,v in [('reward',r),('success',y),('length',l),('cost',c)]:
                np.testing.assert_array_equal(v[mask],f[name][mask])
        # Quantize only for the public trajectory audit. Preserve the unrounded control inputs.
        tape=np.where(mask[:,:,None,None],tok,0.)
        from hashlib import sha256
        stamp=np.array([sha256(np.round(x,5).tobytes()).hexdigest() for x in tape])
        w=g.sets[sp]
        write(path,seed=s,method=m,eval_seed=es(i),split=sp,protocol=digest(PLAN),
              reward=r,success=y,length=l,cost=c,budget=w.get('budget',np.zeros(g.n)),
              common=mask,stamp=stamp,seconds=time.monotonic()-tic,**{k:w[k] for k in ('world','keys','starts') if k in w})
        note('saved',path.name,mask.sum())
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100,sys.argv[3])
