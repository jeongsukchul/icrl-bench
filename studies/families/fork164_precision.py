"""Independent 64-bit NumPy evaluation of score(s) that need precision review."""
import numpy as np
from scipy.special import expit
from fork164_spec import *
from prefix_world import Game
from fork164_direct import Replay,params,load_model

def audit(s,sp):
    a=anchor(s,sp)
    g=Game(82,s)
    g.sets[sp]['keys']=a['keys']
    net=load_model(modeldir(163,s)/'EventFit.msgpack',NET_PLAN)['params']
    def layer(ix,x):
        p=net['Dense_'+str(ix)]
        return x@np.asarray(p['kernel'],float)+np.asarray(p['bias'],float)
    def encode(ix,x):
        v=layer(ix,x)
        return layer(ix+1,v*expit(v))
    actor=params(94,s,'Adapt')
    runner=g.make_roll(Replay(g,None,65),False)
    ix=np.arange(64)
    r,c,y,l,_,x=runner(dict(actor=actor,code=a['z'][ix]),sp,ix,K,0,ES+SPLITS.index(sp))
    np.testing.assert_allclose(r,a['reward'][ix],atol=1.e-6)
    np.testing.assert_array_equal(l,a['length'][ix])
    u=np.concatenate((x[...,:55],x[...,57:63]),-1)
    hit=x[...,-1]>0
    change=np.any(x[...,:50]!=np.roll(x[...,:50],-1,axis=2),-1)
    avail=(np.arange(H)+1<l[...,None])&(x[...,57:63].argmax(-1)>=3)&~hit
    h=encode(0,u).reshape(len(ix),K,H,2,32)
    b=encode(2,a['z'][ix])
    live=np.arange(H)<l[...,None]
    for t in range(1,K):
        logits=np.einsum('bktcd,bd->bktc',h[:,:t],b[:,t])/np.sqrt(32)
        v=np.logaddexp(0,logits[...,0]*(1-2*hit[:,:t]))
        v+=avail[:,:t]*np.logaddexp(0,logits[...,1]*(1-2*change[:,:t]))
        v*=live[:,:t]
        actual=a['scores'][ix,t,2:,a['ix'][ix,t,3]]
        recomputed=np.stack((v.max((1,2)),v.sum((1,2))),1)
        rel=abs(actual-recomputed)/(1+abs(actual))
        i,j=np.unravel_index(rel.argmax(),rel.shape)
        print(t,i,j,actual[i,j],recomputed[i,j],rel.max(),flush=True)
if __name__=='__main__':audit(44,'ID')
