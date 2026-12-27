"""Bilinear predictor and exact streaming sum of squared prediction errors."""
import jax
import jax.numpy as j
from flax import linen as nn
import numpy as np
import optax
from parity_run import Matched
from prefix_run import save_model
from fixed_trial import paused

class Uniform:
    cross_tape=True
    def __init__(self,g):self.a=g.a
    def init(self,n):return ()
    def act(self,p,st,q,rng,ep,mode):
        if self.a==40:
            from official_env import mask
            return jax.random.categorical(rng,j.where(mask(q),0.,-1e9)),()
        return jax.random.randint(rng,(len(q),),0,self.a),()
    def update(self,*args):return ()

def collect(g,batch):
    roll=g.make_roll(Uniform(g),False)
    x=[];l=[]
    for u in range(0,256,batch):
        *_,length,actions,tok=roll(None,'train',np.arange(u,u+batch),g.k,0,170000+g.s*1000+u)
        x.append(tok);l.append(length)
    tok=np.concatenate(x);length=np.concatenate(l)
    assert tok.shape[:3]==(256,g.k,g.h)
    ydim=39 if g.e==177 else 50
    # Both public tokens have final fields done and reward. No reset is a transition.
    w,k,t=np.where(np.arange(g.h)[None,None,:]+1<length[:,:,None])
    assert (tok[w,k,t,-2]==0).all() and (length>0).all()
    x=tok[w,k,t,:-2].astype('f')
    y=tok[w,k,t+1,:ydim]-x[:,:ydim]
    z=np.asarray(g.target()[:256],dtype='f')
    assert np.isfinite(z).all() and z.shape==(256,g.d)
    print('collected',x.shape,y.shape,z.shape,flush=True)
    return tuple(map(j.asarray,(x,y,z,w))),int((w<224).sum())

class Basis(nn.Module):
    dim:int
    @nn.compact
    def __call__(self,u):
        h=nn.silu(nn.Dense(128)(u))
        h=nn.silu(nn.Dense(128)(h))
        return nn.Dense(self.dim*17)(h).reshape(len(u),self.dim,17)
class Code(nn.Module):
    @nn.compact
    def __call__(self,z):
        h=nn.silu(nn.Dense(64)(z))
        return j.concatenate([j.ones_like(z[...,:1]),j.tanh(nn.Dense(16)(h))*.25],-1)

def gram(b,y):
    residual=b.at[:,:,0].add(-y)
    return j.einsum('bdi,bdj->bij',residual,residual)
def scores(matrix,v):
    return j.einsum('bni,bij,bnj->bn',v,matrix,v)
def fit(g,pool,tag,dst,plan,i):
    (x,y,z,w),n=pool
    assert 0<n<len(w) and int(w[n-1])==223 and int(w[n])==224
    seed=jax.random.PRNGKey(g.s+252000)
    a,b,r=jax.random.split(seed,3)
    basis=Basis(y.shape[-1]);code=Code()
    p=(basis.init(a,x[:1]),code.init(b,z[:1]))
    opt=optax.adam(.002)
    state=(p,opt.init(p))
    def loss(p,x,y,z):
        v=code.apply(p[1],z)
        pred=j.einsum('bdi,bi->bd',basis.apply(p[0],x),v)
        return j.square(pred-y).mean()
    @jax.jit
    def block(state,offset,x,y,z,w):
        def one(st,t):
            params,os=st
            idx=jax.random.randint(jax.random.fold_in(r,t),(512,),0,n)
            ids=(w[idx]+int(tag=='Shuffle'))%224
            v,grad=jax.value_and_grad(loss)(params,x[idx],y[idx],z[ids])
            upd,os=opt.update(grad,os,params)
            return (optax.apply_updates(params,upd),os),v
        return jax.lax.scan(one,state,offset+j.arange(100))
    rows=[]
    for step in range(0,3000,100):
        if paused(i):raise SystemExit(8)
        state,vs=block(state,j.int32(step),x,y,z,w)
        value=float(vs.mean())
        assert np.isfinite(value)
        rows.append({'train/updates':step+100,'train/mse':value})
    @jax.jit
    def val(a,b,ids):
        return j.stack([loss(state[0],a,b,z[224+(ids-224+shift)%32]) for shift in (0,1)])
    err=sum(np.asarray(val(x[t:t+2048],y[t:t+2048],w[t:t+2048]))*min(2048,len(w)-t) for t in range(n,len(w),2048))/(len(w)-n)
    assert np.isfinite(err).all()
    rows[-1].update({'valid/mse':float(err[0]),'valid/shuffled':float(err[1]),'train/transitions':n,'valid/transitions':len(w)-n,
                     'train/parameters':sum(int(t.size) for t in jax.tree.leaves(state[0]))})
    save_model(dst,state[0],rows,plan)
    print(tag,'model saved',flush=True)

class Ranker(Matched):
    cross_tape=True
    def __init__(self,g):
        super().__init__(g,'FM')
        self.dim=39 if self.alchemy else 50
        self.width=81 if self.alchemy else 63
    def init(self,n):
        return super().init(n),j.zeros((n,17,17)),j.zeros((n,self.width)),j.zeros(n,bool)
    def act(self,params,st,q,rng,ep,mode):
        (mem,n),mat,prev,allow=st
        p,dyn,rank=params
        # q is public now. The previous action's outcome becomes usable for the first time.
        addition=gram(Basis(self.dim).apply(dyn[0],prev),q[:,:self.dim]-prev[:,:self.dim])
        mat=mat+j.where(allow[:,None,None],addition,0.)
        r,a=jax.random.split(rng)
        mask=j.arange(self.length)[None]<n[:,None]
        eps=j.concatenate([jax.random.normal(r,(len(q),1,self.d)),
                           jax.random.normal(jax.random.fold_in(r,252),(len(q),7,self.d))],1)
        z=self.est.apply(p['est'],mem,mask,r,count=8,noise=eps)
        errors=scores(mat,Code().apply(dyn[1],z))
        choice=j.where(rank>0,errors.argmin(-1),0)
        chosen=z[j.arange(len(q)),choice,None,:]
        logits=self.policy.apply(p['policy'],mem,mask,q,chosen)
        if self.alchemy:
            from official_env import mask as legal
            logits=j.where(legal(q),logits,-1e9)
        finite=j.isfinite(errors).all(-1)&j.isfinite(logits).all(-1)
        # Poison only the audit signal on numerical failure (caught by host before saving).
        return j.where(finite,jax.random.categorical(a,logits),-1),mat
    def update(self,params,st,ep,x,valid,success,proposal):
        memory,mat,prev,_=st
        memory=super().update(params[0],memory,ep,x,valid,success,())
        return memory,j.where(valid[:,None,None],proposal,mat),x[:,:-2],valid & (x[:,-2]==0)
