"""One proposal tensor per public history, three simultaneous evidence scores."""
import numpy as np
import jax
import jax.numpy as j
from count_dark import signals,predict
from partial_agent import public
from control_run import Controller,features
from transfer_outcome_agent import Attempts

# Physical units. A small tolerance protects keepout constraints under float32.
R=np.array([.305]+[.18]*8)
EPS=1e-5
def mesh(r):
    v=np.linspace(r-1.5+EPS,1.5-r-EPS,33)
    return np.stack(np.meshgrid(v,v,indexing='ij'),-1).reshape(-1,2)
GRID=np.stack([mesh(r) for r in R]).astype('f')

def repair(z):
    """Preserve legal coordinates, then place colliding ones in the fixed map order."""
    src=z.reshape(-1,9,2)
    pts=src*1.5
    def place(i,done):
        r=j.asarray(R,dtype=j.float32)[i]
        raw=pts[:,i]
        grid=j.asarray(GRID)[i]
        def test(v):
            ok=(j.abs(v)<=1.5-r).all(-1)&((v*v).sum(-1)>=(r+.10+EPS)**2)
            def check(t,mask):
                d=v-done[:,t,None,:]
                gap=r+j.asarray(R,dtype=j.float32)[t]+EPS
                return mask&((d*d).sum(-1)>=gap*gap)
            return jax.lax.fori_loop(0,i,check,ok)
        # Same per-coordinate test for both raw and grid candidates.
        ok=test(j.broadcast_to(grid,(len(pts),*grid.shape)))
        distance=((raw[:,None]-grid)**2).sum(-1)
        closest=grid[j.argmin(j.where(ok,distance,j.inf),axis=1)]
        fallback=j.where(ok.any(1)[:,None],closest,j.nan)
        return done.at[:,i].set(j.where(test(raw[:,None]),raw,fallback))
    fixed=jax.lax.fori_loop(0,9,place,j.zeros_like(pts))
    return j.where(fixed==pts,src,fixed/1.5).reshape(z.shape)

def score(net,x,l,z):
    xy,y=signals(x)
    valid=(j.arange(75)<l[...,None])[...,None]
    def one(a):
        logits=predict(net,xy,a[:,None,None,:])
        err=j.abs(jax.nn.sigmoid(logits)-y)
        # BCE evaluated as softplus for stable large logits.
        nll=jax.nn.softplus((1-2*y)*logits)
        robust=-j.logaddexp(j.log(.98)-nll,j.log(.01))
        return j.stack([j.where(valid,v,0.).max((1,2)) if i==0 else j.where(valid,v,0.).sum((1,2))
                        for i,v in enumerate((err,nll,robust))],1)
    return jax.lax.map(one,z.swapaxes(0,1)).swapaxes(0,1)

def pick(z,v,constrained):
    v=v.at[:,:,0].set(j.maximum(v[:,:,0],.5))
    row=j.arange(len(z))[:,None]
    goal_ix=j.argmin(v[...,0],axis=1)
    goal=z[row,goal_ix,:2]
    hazards=z[:,:,2:].reshape(len(z),-1,8,2)
    sep=goal[:,None,:,None,:]-hazards[:,:,None,:,:]
    allow=((sep**2).sum(-1)>=(.485/1.5)**2).all(-1)
    haz_ix=j.where(allow|~j.asarray(constrained,bool),v[...,1],j.inf).argmin(1)
    thus=j.concatenate([goal,z[row,haz_ix,2:]],-1)
    return thus,j.stack([goal_ix,haz_ix],-1)

class ScoreAgent(Attempts):
    compact_attempts=True
    def __init__(self,g,est,n):
        super().__init__(g,est,34)
        self.n=n

    def init(self,n):
        x,_,length,last=super().init(n)
        return x,j.zeros((n,24+42*self.n)),length,last

    def update(self,p,state,ep,tok,valid,success,pair):
        x,_,length,_=state
        t=j.where(valid,length[:,ep],self.h)
        x=x.at[j.arange(len(x)),ep,t].set(tok,mode='drop')
        return x,pair,length.at[:,ep].add(valid.astype(j.int32)),ep

    def act(self,p,state,q,rng,ep,mode):
        x,cache,l,last=state
        def propose(_):
            base=jax.random.fold_in(rng,p['seed'])
            keys=jax.random.split(base,32)
            if self.n==64:
                keys=j.concatenate([keys,jax.random.split(jax.random.fold_in(base,159),32)])
            def arm(args):
                history,length,rule=args
                data=public(80,history,length,j.full((256,),ep),None)
                z=jax.vmap(lambda a:self.est.apply(p['est'],data,0,a),out_axes=1)(keys[:self.n])
                used=jax.lax.cond(mode==1,repair,lambda a:a,z)
                scores=score(p['net'],history,length,used)
                sel,ix=pick(used,scores,mode==1)
                return j.concatenate([sel[:,rule],ix.reshape(256,-1),z.reshape(256,-1),
                                      used.reshape(256,-1),scores.reshape(256,-1)],-1)
            arms=(x.reshape(-1,256,20,75,34),l.reshape(-1,256,20),p['rules'])
            return jax.lax.map(arm,arms).reshape(len(x),-1)
        pair=jax.lax.cond(ep==last,lambda _:cache,propose,None)
        return Controller(80).apply(p['actor'],features(80,q,pair[:,:18])),pair
