"""Independent CPU replay checks on first split batch using the original Game and NumPy scores."""
from event_spec import *
import numpy as np
import jax
import jax.numpy as j
from prefix_world import Game
from prefix_run import load_model
from control_run import params, Controller, features
from scipy.special import logsumexp,expit
from transfer_outcome_agent import Attempts

class Replay(Attempts):
    compact_attempts=True
    def act(self,p,state,q,rng,ep,mode):
        code=p['code'][:,ep]
        y=Controller(self.e).apply(p['actor'],features(self.e,q,code))
        return jax.random.categorical(jax.random.split(rng)[1],y),j.concatenate((code,code),1)

def audit(i):
    s=42
    g=Game(ENV[i],s)
    size=256 if i==162 else 64
    agent=Replay(g,None,21 if i==162 else 65)
    runner=g.make_roll(agent,False)
    actor=params(101 if i==162 else 94,s,'Adapt')
    net=load_model(modeldir(i,s)/'EventFit.msgpack',PLAN)['params']
    def layer(ix,x):
        p=net['Dense_'+str(ix)]
        return x@np.asarray(p['kernel'],float)+np.asarray(p['bias'],float)
    def encode(ix,x):
        v=layer(ix,x)
        return layer(ix+1,v*expit(v))
    for sid,sp in enumerate(SPLITS):
        for name in ('UniformN64AllMax','UniformN4MaxNLL','UniformN64SumNLL'):
            with np.load(raw(i,s,name,sp)) as f:d=dict(f)
            for w in g.sets[sp]:g.sets[sp][w]=d[w]
            z=d['z'][:size]
            r,c,y,l,pair,x=runner(dict(actor=actor,code=z),sp,np.arange(size),g.k,0,ES[i]+sid)
            np.testing.assert_allclose(r,d['reward'][:size],atol=1e-5)
            np.testing.assert_array_equal(l,d['length'][:size])
            np.testing.assert_array_equal(x[:,:,0,5:11 if i==162 else 11].argmax(-1) if i==162 else x[:,:,0,57:63].argmax(-1),d['action'][:size])
            live=np.arange(g.h)<l[...,None]
            if i==162:
                u=np.concatenate((x[...,:3],x[...,5:11]),-1)
                target=x[...,11:19].argmax(-1)-1
            else:
                u=np.concatenate((x[...,:55],x[...,57:63]),-1)
                hit=x[...,-1]>0
                change=np.any(x[...,:50]!=np.roll(x[...,:50],-1,axis=2),-1)
                avail=(np.arange(g.h)+1<l[...,None])&(x[...,57:63].argmax(-1)>=3)&~hit
            a=encode(0,u).reshape(size,g.k,g.h,-1,32)
            b=encode(2,z)
            for t in (1,g.k//2,g.k-1):
                logits=np.einsum('bktcd,bd->bktc',a[:,:t],b[:,t])/np.sqrt(32)
                if i==162:
                    v=logsumexp(logits,axis=-1)-np.take_along_axis(logits,target[:,:t,...,None],axis=-1)[...,0]
                else:
                    v=np.logaddexp(0,logits[...,0]*(1-2*hit[:,:t]))
                    v+=avail[:,:t]*np.logaddexp(0,logits[...,1]*(1-2*change[:,:t]))
                v*=live[:,:t]
                jx=next(ix for ix,r in enumerate(RULES) if name.endswith(r))
                ix=d['ix'][:size,t,jx]
                actual=d['scores'][np.arange(size),t,2:,ix]
                np.testing.assert_allclose(actual,np.stack((v.max((1,2)),v.sum((1,2))),1),atol=.0001,rtol=.00005)
            note(i,sp,name,'closed-loop replay and independent max/sum OK')
if __name__=='__main__':
    import sys
    audit(int(sys.argv[1]))
