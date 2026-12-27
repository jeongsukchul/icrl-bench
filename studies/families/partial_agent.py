"""A shared estimator with causal public evidence. No ground truth in act()."""
import jax
import jax.numpy as j
from flax import linen as nn
from control_run import Controller,features
from prefix_model import Memory,Read
from partial_spec import CONT
from transfer_outcome_agent import Attempts

def public(e,x,length,n,goal_weight,q=None):
    b,k,h,w=x.shape
    live=(j.arange(k)<n[:,None])[:,:,None]&(j.arange(h)<length[:,:,None])
    valid=live.reshape(b,-1)
    row=j.arange(b)
    past=j.where(live[...,None],x,0.).reshape(b,k*h,w)
    if e==90:
        a=past[...,5:11].argmax(-1)
        rows=(past[...,-1:]==1)*jax.nn.one_hot(a//2,3)
        axis=past[...,:3]*(2*(a%2)-1)[...,None]
        first=rows*(rows.cumsum(1)==1)
        v=j.einsum('bkr,bkc->brc',first,axis).reshape(b,9)
        mask=j.repeat(rows.any(1),3,axis=1)
    elif e==86:
        hit=(j.rint(past[...,5:6]*3)>j.arange(3))&valid[...,None]
        data=past[row[:,None],hit.argmax(1),8:14].reshape(b,3,3,2)
        v=data[:,j.arange(3),j.arange(3)].reshape(b,6)
        mask=j.repeat(hit.any(1),2,axis=1)
    elif e==82:
        # Public goal is available at reset even for an empty history.
        g=goal_weight.shape[0]//16
        goal=q[:,-(g+2):-2] if q is not None else x[:,0,0,-(g+10):-10]
        v=jax.nn.one_hot(j.rint(goal*15).astype(int),16).reshape(b,-1)@goal_weight
        mask=j.ones_like(v,bool)  # additive term only, not a coordinate mask
    else:
        hit=valid&(past[...,-1]==1)
        xy=past[row,hit.argmax(1),-5:-3]
        if e==81:
            cross=valid&(past[...,0]<.5)&(past[...,-5]==.5)&(past[...,-3]==0)
            gate=j.rint(past[row,cross.argmax(1),-4]/.6)+1
            v=j.concatenate([jax.nn.one_hot(gate,3),xy[:,1:]],1)
            mask=j.stack([cross.any(1)]*3+[hit.any(1)],1)
        else:
            assert e==80
            v=j.pad(xy,((0,0),(0,16)))
            mask=hit.any(1)[:,None]&(j.arange(18)<2)
    return past,valid,j.where(mask,v,0.),mask

class Partial(nn.Module):
    head:str
    d:int
    additive:bool
    def setup(self):
        self.mem=Memory()
        self.slots=self.param('query',nn.initializers.normal(.1),(1,4,32))
        self.anchors=nn.Dense(32)
        self.read=Read()
        self.inp=nn.Dense(32)
        self.decode=Read()
        self.output=nn.Dense({'Point':self.d,'FM':self.d,'Gaussian':2*self.d+1,'GMM4':4*(2*self.d+1)}[self.head])
    def __call__(self,data,mode,key,target=None):
        past,valid,v,mask=data
        b,d=v.shape
        # 0 Free / 1 Write, 2 Input, 3 Cond. No arm tag before evidence.
        seen=mask&(mode>=2)
        part=mask&(mode==3)
        lock=part & (not self.additive)
        offset=j.where(part,v,0.) if self.additive else j.zeros_like(v)
        u=j.concatenate([v*seen,seen,part],-1)
        h=self.read(self.slots+self.anchors(u)[:,None,:],self.mem(past),valid)
        def decode(z,t):
            qry=self.inp(j.concatenate([z,t],1))[:,None,:]
            return self.output(self.decode(qry,h,j.ones(h.shape[:2],bool))[:,0])
        kn,kt,kc=jax.random.split(key,3)
        eps=j.where(lock,0.,jax.random.normal(kn,(b,d)))
        def reduce(a):
            return (j.where(lock,0.,a).sum(-1)/j.maximum(1,(~lock).sum(-1))).mean()
        if target is not None:target=target-offset
        if self.head=='FM':
            if target is not None:
                t=jax.random.uniform(kt,(b,1))
                noisy=j.where(lock,v,(1-t)*eps+t*target)
                return reduce((decode(noisy,t)-(target-eps))**2)
            def euler(i,z):
                vel=decode(z,j.full((b,1),i/16.))
                return j.where(lock,v,z+vel/16.)
            z=jax.lax.fori_loop(0,16,euler,j.where(lock,v,eps))
        else:
            z=decode(j.zeros_like(v),j.ones((b,1)))
            if self.head=='Point':
                if target is not None:return reduce((z-target)**2)
            else:
                p=z.reshape(b,-1,2*d+1)
                logit,mu,ls=p[:,:,0],p[:,:,1:d+1],p[:,:,d+1:].clip(-5.,2.)
                if target is not None:
                    ll=-.5*((target[:,None]-mu)*j.exp(-ls))**2-ls-.91893853
                    mix=nn.log_softmax(logit)+j.where(lock[:,None],0.,ll).sum(-1)
                    nll=-jax.scipy.special.logsumexp(mix,axis=1)
                    num=(~lock).sum(1)
                    return j.where(num>0,nll/j.maximum(1,num),0.).mean()
                a=jax.random.categorical(kc,logit)
                z=(mu+j.exp(ls)*eps[:,None])[j.arange(b),a]
        if self.additive:return j.tanh(z+offset)
        return j.where(mask&(mode>0),v,z.clip(-1,1))

class Roll(Attempts):
    def act(self,p,state,q,rng,ep,mode):
        x,z,length,last=state
        noise,ak=jax.random.split(rng)
        def sample(_):
            data=public(self.e,x,length,j.full((len(q),),ep),p['goal'],q)
            code=self.est.apply(p['est'],data,mode,noise)
            if self.e==81:code=code.at[:,:3].set(jax.nn.one_hot(code[:,:3].argmax(1),3))
            return j.concatenate((data[3],code),1)
        pair=jax.lax.cond(ep==last,lambda _:z[:,ep],sample,None)
        y=Controller(self.e).apply(p['actor'],features(self.e,q,pair[:,self.d:]))
        return (y if self.e in CONT else jax.random.categorical(ak,y)),pair
