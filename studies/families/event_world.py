import sys
import numpy as np
import jax
from event_spec import *
from prefix_model import Agent
from prefix_run import load_model
from partial_run import prepare
from event_net import fit

def setup(i,s):
    guard(i)
    g,bank=prepare(SRC[i],s)
    rng=np.random.default_rng(ES[i])
    if i==162:
        seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
        group=np.stack([np.concatenate([row[row==a] for a in rng.permutation(3)]) for row in seq])
        for sp,v in zip(SPLITS,(seq,group)):
            g.sets[sp]=dict(world=np.tile(np.arange(48),32),order=np.repeat(v,48,axis=0))
    else:
        for sp in SPLITS:
            old=g.sets[sp]['keys']
            new=rng.integers(0,2**32,size=old.shape,dtype=np.uint32)
            assert not (new==old).all(-1).any()
            g.sets[sp]['keys']=new
    return g,bank

def direct(i,s):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g,bank=setup(i,s)
    fit(i,g,bank)
    for m in DIRECT:
        guard(i)
        ag=Agent(m[:-4],g.d,g.a,False,g.k*g.h)
        params=load_model(modeldir(g.e,s)/(m+'.msgpack'))
        runner=g.make_roll(ag,False)
        for sid,sp in enumerate(SPLITS):
            if raw(i,s,m,sp).exists():continue
            size=256 if i==162 else 64
            blocks=[runner(params,sp,np.arange(b,b+size),g.k,0,ES[i]+sid+2*b) for b in range(0,g.n,size)]
            r,c,y,l=[np.concatenate(t) for t in zip(*blocks)]
            assert np.isfinite(r).all() and (l>0).all()
            persist(i,s,m,sp,reward=r,success=y,length=l,**g.sets[sp])
            note(i,s,m,sp,'saved')
if __name__=='__main__':direct(int(sys.argv[2]),int(sys.argv[1]))
