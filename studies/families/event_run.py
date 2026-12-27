"""Registered closed-loop evaluation with shared random streams and separate histories."""
import sys,time
import jax
import jax.numpy as j
import numpy as np
from event_spec import *
from event_policy import make
from event_world import setup
from prefix_run import load_model
from control_run import params

def priors(i,g,w):
    with np.load(modeldir(132 if i==162 else 134,g.s)/'attempts.npz') as f:
        ids=f['index']
    if i==162:
        return g.rules,g.rules[g.sets['train']['world'][ids]]
    a,b=[g.expert['context'][name] for name in ('Dense_0','Dense_1')]
    def hidden(r):
        v=jax.nn.one_hot(r,16).reshape(*r.shape[:-1],-1)
        h=jax.nn.relu(v@a['kernel']+a['bias'])
        return (h*(r[...,:1]!=0)).sum(-2)@b['kernel'][-48:]+b['bias']
    r=g.rules['train'].rules[ids]
    t=j.tanh(hidden(r)+jax.nn.one_hot(g.rules['train'].goal[ids],16).reshape(len(ids),-1)@w)
    np.testing.assert_allclose(t,g.target()[ids],atol=2e-5)
    with np.load(REPO/'runs/xland_z64/train.npz') as f:
        all_rules=np.unique(f['rules'],axis=0)
    return hidden(j.asarray(all_rules)),hidden(r)

def run(i,s):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g,data=setup(i,s)
    w=data[-1]
    frozen=dict(net=load_model(modeldir(i,s)/'EventFit.msgpack',PLAN),actor=params(101 if i==162 else 94,s,'Adapt'),
                ref=j.tanh(data[2]) if i==163 else data[2],w=w)
    banks=priors(i,g,w)
    size=256 if i==162 else 64
    for mid,m in enumerate(SOURCES):
        guard(i)
        head=None if mid<2 else m
        runner=make(g,head)
        p=dict(frozen)
        if head:p['est']=load_model(modeldir(SRC[i],s)/('Fit'+m+'.msgpack'),OLD)
        bank=banks[mid] if mid<2 else banks[1]
        for sid,sp in enumerate(SPLITS):
            guard(i)
            if all(raw(i,s,label(m,n,r),sp).exists() for n,r in product(NS,RULES)):continue
            start=time.monotonic()
            chunks=[]
            for b in range(0,g.n,size):
                guard(i)
                batch=g.data(sp,np.arange(b,b+size))
                res=runner(p,batch,bank,j.int32(ES[i]+sid+b*2))
                chunks.append(tuple(np.asarray(v).swapaxes(0,1).swapaxes(1,2) for v in res))
            # [decision rule, world, episode, ...]
            arrays=[np.concatenate(v,axis=1) for v in zip(*chunks)]
            assert all(np.isfinite(v).all() for v in arrays)
            r,hit,length,act,z,ix,diag,sig,mat=arrays
            assert r.shape==(8,g.n,g.k) and (diag[...,7]==1).all()
            assert (length>0).all() and (length<=g.h).all()
            for v in (r,hit,length,act,z,ix,sig,mat):
                assert np.all(v[:,:,0]==v[0,:,0]),v.shape
            if mid<2:assert (sig==sig[0]).all()
            for a,(n,rule) in enumerate(product(NS,RULES)):
                name=label(m,n,rule)
                path=raw(i,s,name,sp)
                selected=ix[a,:,:,a%4]
                score=mat[a,:,:,:,:n]
                np.testing.assert_array_equal(score.argmin(-1),ix[a])
                if path.exists():
                    with np.load(path) as prev:np.testing.assert_array_equal(prev['reward'],r[a])
                    continue
                persist(i,s,name,sp,reward=r[a],success=hit[a],length=length[a],action=act[a],
                        z=z[a],ix=ix[a],diag=diag[a],sig=sig[a,:,:,:n],scores=score,**g.sets[sp])
            note(i,s,m,sp,'saved',round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1]))
