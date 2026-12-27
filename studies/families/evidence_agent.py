"""Shared public observations. Only carry verified slots across reset boundaries."""
import numpy as np
import jax
import jax.numpy as j
from prefix_model import Agent
from transfer_outcome_agent import Attempts
from partial_agent import public
from control_run import Controller,features
from evidence_spec import CONT

def event(e,tok,xp):
    one=lambda x,w: (x[...,None]==xp.arange(w)).astype('float32')
    if e==81:
        cross=(tok[...,0]<.5)&(tok[...,-5]==.5)&(tok[...,-3]==0)
        gate=one(xp.rint(tok[...,-4]/.6)+1,3)
        return xp.concatenate((gate,tok[...,-4:-3]),-1),xp.stack([cross]*3+[tok[...,-1]==1],-1)
    if e==80:
        xy=tok[...,-5:-3]
        return xp.concatenate([xy,xp.zeros((*xy.shape[:-1],16),'float32')],-1),(tok[...,-1:]==1)&(xp.arange(18)<2)
    if e==90:
        act=tok[...,5:11].argmax(-1)
        v=tok[...,:3]*(2*(act%2)-1)[...,None]
        hit=(tok[...,-1:]==1)&(one(act//2,3)>0)
        return xp.concatenate([v]*3,-1).astype('float32'),xp.repeat(hit,3,axis=-1)
    assert e==86
    return tok[...,8:14],xp.repeat(xp.rint(tok[...,5:6]*3)>xp.arange(3),2,axis=-1)

def snapshot(e,x,length):
    """NumPy reference. Output at start of episode, no current-episode evidence."""
    b,k,h,_=x.shape
    val,hit=event(e,x,np)
    hit &= (np.arange(h)<length[...,None])[...,None]
    at=hit.argmax(2)
    first=np.take_along_axis(val,at[:,:,None,:],2)[:,:,0]
    hit=hit.any(2)
    assigned=hit & (hit.cumsum(1)==1)
    def lag(a):return np.concatenate([np.zeros_like(a[:,:1]),a[:,:-1]],1)
    return lag(np.where(assigned,first,0.).cumsum(1)),lag(hit.cumsum(1)>0)

def augment(e,k,x,q,valid):
    # Compact or padded data. Episode numbers in the public query handle early stops.
    ep=np.rint(q[..., -2 if e in (81,90) else -1]*k).astype(int)
    assert np.all((ep[valid]>=0)&(ep[valid]<k))
    val,hit=event(e,x,np)
    hit &= valid[...,None]
    at=hit.argmax(1)
    first=np.take_along_axis(val,at[:,None,:],1)
    first_ep=np.take_along_axis(ep,at,1)[:,None]
    known=(ep[...,None]>first_ep)&hit.any(1)[:,None]&valid[...,None]
    return np.concatenate([q,np.where(known,first,0.),known],-1).astype('f')

class DirectMemory(Agent):
    def __init__(self,g):
        super().__init__('DPT',g.d,g.a,g.e in CONT,g.k*g.h)
        self.e=g.e
    def init(self,n):
        return super().init(n),j.zeros((n,self.d)),j.full((n,self.d),-1,j.int32)
    def act(self,p,st,q,rng,ep,mode):
        hist,v,seen=st
        mask=(seen>=0)&(seen<ep)
        qry=j.concatenate((q,j.where(mask,v,0.),mask),1)
        return super().act(p,hist,qry,rng,ep,mode)
    def update(self,p,st,ep,x,valid,success,proposal):
        hist,v,seen=st
        cand,hit=event(self.e,x,j)
        take=valid[:,None]&hit&(seen<0)
        return (super().update(p,hist,ep,x,valid,success,proposal),
                j.where(take,cand,v),j.where(take,ep,seen))

def substitute(p,ep,mask,v,prev,was,e):
    # Donors are from a disjoint train archive, matched at this exact prefix length.
    dm=p['dm'][:,ep]
    dv=p['dv'][:,ep]
    ok=(mask[:,None,:]==dm[None]).all(-1)
    if e==80:ok &= (p['bin'][:,None]==p['dbin'][None])
    if e==90:
        # A signed permutation cannot reuse an axis from an already fixed row.
        used=j.abs(j.where(was,prev,0.)).reshape(len(v),3,3).sum(1)
        new=j.abs(dv.reshape(len(dv),3,3))
        introduced=j.einsum('nr,brc->nbc',(mask & ~was)[:,::3].astype(float),new)
        ok &= (introduced*used[:,None]).sum(-1)==0
    index=j.where(ok,p['draw'][:,ep],-1.).argmax(1)
    return j.where(was,prev,j.where(ok.any(1)[:,None],dv[index],v))

class Content(Attempts):
    compact_attempts=True
    def act(self,p,state,q,rng,ep,mode):
        x,z,length,last=state
        noise,ak=jax.random.split(rng)
        def sample(_):
            past,valid,v,mask=public(self.e,x,length,j.full((len(q),),ep),None)
            prev=z[:,j.maximum(0,ep-1)]
            swap=substitute(p,ep,mask,v,prev[:,self.d:],prev[:,:self.d]>0,self.e)
            prior=mode>=3
            code=self.est.apply(p['est'],(j.where(prior,0.,past),valid&~prior,v,mask),0,noise)
            use=j.where((mode==2)|(mode==4),swap,v)
            code=j.where(mask&(mode!=0),use,code)
            if self.e==81:code=code.at[:,:3].set(jax.nn.one_hot(code[:,:3].argmax(1),3))
            return j.concatenate([mask,code],1)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],sample,None)
        a=Controller(self.e).apply(p['actor'],features(self.e,q,pair[:,self.d:]))
        return (a if self.e in CONT else jax.random.categorical(ak,a)),pair
