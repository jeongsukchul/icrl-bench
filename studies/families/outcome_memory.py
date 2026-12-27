"""Causal residual keys/values for completed public episodes."""
from flax import linen as nn
import jax
import jax.numpy as j
from prefix_model import encode
from control_run import Controller,features
from outcome_bank import execute
from outcome_spec import ARMS

K,H=20,75
class Adapter(nn.Module):
    @nn.compact
    def __call__(self,x):
        return nn.Dense(32,kernel_init=nn.initializers.zeros)(nn.silu(nn.Dense(48)(x)))

def shuffle_pairs(z,first,completed,key):
    # Preserve whether a recorded attempt was made before or after the first hit.
    # Use a circular derangement within each contiguous stratum, never a future row.
    start=j.arange(K)[None,:]
    cut=j.minimum(first+1,completed)[:,None]
    lo=j.where(start<cut,0,cut)
    size=j.where(start<cut,cut,completed[:,None]-cut)
    u=jax.random.uniform(key,(len(z),2))
    shift=j.where(start<cut,u[:,:1],u[:,1:])
    shift=1+(shift*j.maximum(1,size-1)).astype(j.int32)
    index=lo+(start-lo+shift)%j.maximum(size,1)
    return z[j.arange(len(z))[:,None],j.where(start<completed[:,None],index,start)]

def discount(rc):
    def add(c,x):
        y=x+.99*c
        return y,y
    return j.moveaxis(jax.lax.scan(add,j.zeros_like(rc[:,:,0]),j.moveaxis(rc,2,0),reverse=True)[1],0,2)

def fields(x,z,length,completed,mode,key,e):
    live=(j.arange(K)<completed[:,None])[:,:,None]&(j.arange(H)<length[:,:,None])
    x=j.where(live[...,None],x,0.)
    z=j.where((j.arange(K)<completed[:,None])[...,None],z,0.)
    first=j.where(x[..., -1].sum(-1)>0,j.arange(K),K).min(1)
    use=j.array([[a in ('C','E','F','G','J'),a in ('E','D','G'),a in ('F','J'),
                  a in ('G','J'),a=='H'] for a in ARMS])[mode]
    pair=jax.lax.cond(use[3],lambda _:shuffle_pairs(z,first,completed,key),lambda _:z,None)
    pair=j.broadcast_to(pair[:,:,None,:],(*x.shape[:3],z.shape[-1]))
    rc=j.stack((x[..., -1],x[..., -3]/(75 if e==80 else 1)),axis=-1)
    scores=j.where(use[2],discount(rc),j.where(use[1],rc.sum(2,keepdims=True),0.))
    contact=(x[...,-3:-2]>0)&use[4]
    feat=j.concatenate((x,pair*use[0],scores,contact*x[...,-5:-3],contact),-1)
    return j.where(live[...,None],feat,0.).reshape(len(x),K*H,-1),live.reshape(len(x),K*H)

def adapted(estmem,adapter,x,z,length,completed,mode,key,e):
    f,valid=fields(x,z,length,completed,mode,key,e)
    base=encode(estmem,f[...,:x.shape[-1]])
    delta=Adapter().apply(adapter,f)
    return base+j.where(mode>=2,delta,0.),valid

class MemoryAgent:
    attempt_trace=True
    def __init__(self,g,est,width):
        self.e,self.d,self.est,self.width=g.e,g.d,est,width
    def init(self,n):
        return (j.zeros((n,K,H,self.width)),j.zeros((n,K,2*self.d)),j.zeros((n,K),j.int32),
                j.int32(-1),j.zeros(n,bool),j.zeros((n,2)),j.full((n,),-1,j.int32))
    def act(self,p,state,q,rng,ep,mode):
        x,z,length,last,found,xy,gate=state
        def sample(_):
            key,sk=jax.random.split(rng)
            noise=jax.random.normal(key,(len(q),1,self.d))
            mem,mask=adapted(p['estmem'],p['adapter'],x,z,length,j.full((len(q),),ep),mode,sk,self.e)
            raw=self.est.apply(p['est'],mem,mask,key,1,noise=noise)[:,0]
            code=execute(self.e,raw,found&(mode!=0),xy)
            if self.e==81:
                chosen=j.where(((gate>=0)&(mode==ARMS.index('H')))[:,None],
                               jax.nn.one_hot(gate,3),code[:,:3])
                code=code.at[:,:3].set(chosen)
            return j.concatenate((raw,code),1)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],sample,None)
        a=Controller(self.e).apply(p['actor'],features(self.e,q,pair[:,self.d:]))
        return a,pair
    def update(self,p,state,ep,tok,valid,success,pair):
        x,z,length,last,found,xy,gate=state
        t=j.minimum(length[:,ep],H-1)
        # Dead lanes never write padding or alter the recorded terminal observation.
        x=x.at[j.arange(len(x)),ep,j.where(valid,t,H)].set(tok,mode='drop')
        z=z.at[:,ep].set(pair)
        length=length.at[:,ep].add(valid.astype(j.int32))
        if self.e==81:
            passed=valid&(tok[:,0]<.5)&(tok[:,-5]==.5)&(tok[:,-3]==0)
            gate=j.where(passed&(gate<0),j.clip(j.rint(tok[:,-4]/.6)+1,0,2).astype(j.int32),gate)
        hit=valid&(tok[:,-1]==1)
        return x,z,length,ep,found|hit,j.where((hit&~found)[:,None],tok[:,-5:-3],xy),gate
