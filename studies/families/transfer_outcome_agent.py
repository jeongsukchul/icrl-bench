"""Previous episode memory only. The underlying code sampler and controller are frozen."""
import jax
import jax.numpy as j
from transfer_outcome_spec import *
from outcome_memory import Adapter,discount
from prefix_model import encode
from control_run import Controller,features

def inputs(x,pairs,length,n,mode,key,e):
    b,k,h,_=x.shape
    idx=j.arange(k)
    valid=(idx<n[:,None])[:,:,None]&(j.arange(h)<length[:,:,None])
    x=j.where(valid[...,None],x,0.)
    # With two completed attempts only a swap is possible. With one, keep identity.
    offset=jax.random.randint(key,(b,1),1,j.maximum(2,n[:,None]))
    shuffled=(idx+offset)%j.maximum(n[:,None],1)
    flags=j.array([[a in ('C','E','F','G','J','P'),a in ('D','E','G','P'),
                    a in ('F','J'),a in ('G','J','P')] for a in ARMS])[mode]
    visible_pairs=pairs[j.arange(b)[:,None],j.where(flags[3],shuffled,idx)]
    codes=j.broadcast_to(visible_pairs[:,:,None,:],(b,k,h,pairs.shape[-1]))
    r=x[..., -1:]/(h if e in (84,86) else 1.)
    scores=j.where(flags[2],discount(r),j.where(flags[1],r.sum(2,keepdims=True),0.))
    values=j.concatenate((x,codes*flags[0],scores),-1)
    return j.where(valid[...,None],values,0.).reshape(b,k*h,-1),valid.reshape(b,k*h)

def memory(w,adapter,x,pairs,length,n,mode,key,e):
    f,mask=inputs(x,pairs,length,n,mode,key,e)
    base=encode(w,f[...,:x.shape[-1]])
    return base+j.where((mode>=2)&(mode!=ARMS.index('H')),Adapter().apply(adapter,f),0.),mask

def reuse(e,x,z,mask,raw,mode):
    b,k,h,_=x.shape
    lane=j.arange(b)
    observed=mask.reshape(b,k,h)
    hard=mode==ARMS.index('H')
    if e==84:
        hit=observed&(x[..., -1]>0)
        coords=x[..., -4:-2].reshape(b,k*h,2)
        first=coords[lane,hit.reshape(b,-1).argmax(-1)]
        code=j.where(hit.any((1,2))[:,None],first,raw)
    elif e==90:
        # A public +15 identifies the row selected by the potion colour and its sign.
        hit=observed[:,:,0]&(x[:,:,0,-1]==1)
        a=x[:,:,0,5:11].argmax(-1)
        row=jax.nn.one_hot(a//2,3)
        success=hit&(hard|(hit.cumsum(1)==1))
        touched=success[...,None]*row
        mapped=x[:,:,0,:3]*(2*(a%2)-1)[...,None]
        first=touched*(touched.cumsum(1)==1)
        known=j.einsum('bkr,bkc->brc',first,mapped)
        code=j.where(touched.any(1)[...,None],known,raw.reshape(b,3,3)).reshape(b,9)
    elif e==82:
        hit=(observed&(x[..., -1]>0)).any(2)
        prev=observed.any(2).sum(1)-1
        ix=j.where(hard,hit.argmax(1),j.maximum(0,prev))
        code=j.where(hit[lane,ix,None],z[lane,ix,raw.shape[1]:],raw)
    elif e==86:
        # Query contains public progress and recorded finger XY, never expert targets.
        past=x.reshape(b,k*h,-1)
        hit=(j.rint(past[...,5:6]*3)>j.arange(3))&mask[...,None]
        known=past[lane[:,None],hit.argmax(1),8:14].reshape(b,3,3,2)
        col=j.arange(3)
        fills=known[:,col,col]
        take=hit.any(1)&(hard|(col==0))
        code=j.where(take[...,None],fills,raw.reshape(b,3,2)).reshape(b,6)
    else:raise ValueError(e)
    return j.where(mode==0,raw,code)

class Attempts:
    attempt_trace=True
    def __init__(self,g,est,width):
        self.e,self.d,self.est,self.width=g.e,g.d,est,width
        self.k,self.h=g.k,g.h
    def init(self,n):
        return (j.zeros((n,self.k,self.h,self.width)),j.zeros((n,self.k,2*self.d)),
                j.zeros((n,self.k),j.int32),j.int32(-1))
    def act(self,p,state,q,rng,ep,mode):
        x,z,length,last=state
        noise,ak=jax.random.split(rng)
        def sample(_):
            sk=jax.random.fold_in(noise,3000)
            eps=jax.random.normal(noise,(len(q),1,self.d))
            v,mask=memory(p['estmem'],p['adapter'],x,z,length,j.full((len(q),),ep),mode,sk,self.e)
            raw=self.est.apply(p['est'],v,mask,noise,1,noise=eps)[:,0]
            code=reuse(self.e,x,z,mask,raw,mode)
            return j.concatenate((raw,code),1)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],sample,None)
        code=pair[:,self.d:]
        y=Controller(self.e).apply(p['actor'],features(self.e,q,code))
        a=y if self.e in CONT else jax.random.categorical(ak,y)
        if self.e==84:
            hold=(mode==ARMS.index('H'))&((q[:,:2]==code).all(1))
            a=j.where(hold,4,a)
        return a,pair
    def update(self,p,state,ep,tok,valid,success,pair):
        x,z,length,_=state
        t=j.where(valid,length[:,ep],self.h)
        x=x.at[j.arange(len(x)),ep,t].set(tok,mode='drop')
        return x,z.at[:,ep].set(pair),length.at[:,ep].add(valid.astype(j.int32)),ep
