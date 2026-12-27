"""Matched action supervision with causal histories and optional context targets."""
import sys,time,json,hashlib
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import linen as nn
from prefix_model import Agent,Memory,Read,encode
from prefix_world import key
from prefix_run import compact,archive,save_model,load_model
from parity_spec import *

class Mixture(nn.Module):
    d:int
    @nn.compact
    def __call__(self,mem,mask,rng,target=None):
        heads=self.param('query',nn.initializers.normal(.1),(1,4,32))
        h=Read()(j.broadcast_to(heads,(len(mem),4,32)),mem,mask)
        x=nn.silu(nn.Dense(96)(h.reshape(len(mem),-1)))
        x=nn.silu(nn.Dense(96)(x))
        stats=nn.Dense(4*(1+2*self.d))(x).reshape(len(mem),4,-1)
        p=stats[:,:,0]
        mu,ls=j.split(stats[:,:,1:],2,-1)
        ls=ls.clip(-4,1)
        if target is not None:
            comp=-(ls+.5*((mu-target[:,None])*j.exp(-ls))**2).sum(-1)
            return -jax.scipy.special.logsumexp(jax.nn.log_softmax(p)+comp,axis=1).mean()/self.d
        a,b=jax.random.split(rng)
        index=jax.random.categorical(a,p)
        return (mu+j.exp(ls)*jax.random.normal(b,mu.shape))[j.arange(len(mem)),index,None]

class Matched(Agent):
    def __init__(self,g,m):
        self.alchemy=g.e==177
        self.aux=m=='DPTAux'
        super().__init__({'DPTAux':'Point','FMReplay':'FM'}.get(m,m),g.d,g.a,
                         getattr(g,'continuous',g.e in (80,81,86,87,89)),g.k*g.h)
        if m=='GMM4':self.est=Mixture(g.d)
    def logits(self,p,mem,mask,q,rng):
        if self.est and not self.aux:
            arg={} if self.kind=='GMM4' else dict(noise=jax.random.normal(rng,(len(q),1,self.d)))
            z=jax.lax.stop_gradient(self.est.apply(p['est'],mem,mask,rng,**arg))
        else:z=j.zeros((len(q),0,1))
        logits=self.policy.apply(p['policy'],mem,mask,q,z)
        if self.alchemy:
            from official_env import mask as legal
            logits=j.where(legal(q),logits,-1e9)
        return logits,z
    def act(self,p,st,q,rng,ep,mode):
        r,a=jax.random.split(rng)
        mem,n=st
        logits,z=self.logits(p,mem,j.arange(self.length)[None]<n[:,None],q,r)
        action=logits if self.policy.continuous else jax.random.categorical(a,logits)
        return action,z
    def init(self,n):
        return j.zeros((n,self.length,32)),j.zeros(n,j.int32)
    def update(self,p,st,ep,x,valid,success,proposal):
        from prefix_model import append
        return append(st,encode(p['polmem'],x),valid)

def reacher_times(offsets, horizon):
    """Resolve collisions when two adjacent strata share a fractional boundary."""
    width = offsets.shape[1]
    assert horizon >= 2 * width
    duplicate = np.diff(offsets, axis=1) == 0
    if duplicate.any():
        offsets = offsets.copy()
        offsets[:, 1:] += duplicate
    assert (offsets >= 0).all() and (offsets < horizon).all()
    assert (np.diff(offsets, axis=1) > 0).all()
    assert (offsets * width < horizon * (np.arange(width) + 1)).all()
    assert ((offsets + 1) * width > horizon * np.arange(width)).all()
    return offsets

def train(g,i,s,m,ag,order=None):
    folder=modeldir(i,s) if order is None else order.folder
    protocol=plan_for(i) if order is None else order.protocol
    path=folder/(m+'.msgpack')
    if path.with_suffix('.json').exists():return load_model(path,protocol)
    tic=time.monotonic()
    _,n,k,h,b,t,_=TASK[i]
    online=m=='ASTEROID'
    replay=m=='FMReplay' or i==195
    inputs=modeldir(177,s) if i==195 else folder
    if order is not None:
        replay=order.replay
        inputs=order.inputs
    if i==195:
        from replay195 import verify
        verify(s)
        assert g.e==177 and ag.alchemy and not online
    L=k*h
    if replay and order is None:assert (inputs/'ASTEROID.json').exists()
    if online:roll=g.make_roll(ag,True)
    elif not replay:fixed=archive(g)
    targets=g.target()
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    def loss(p,pool,idx,rng):
        x,q,y,z,times=pool
        mask=j.arange(L)[None]<times[idx,None]
        mem=encode(p['polmem'],x[idx//t])
        act,_=ag.logits(p,mem,mask,q[idx],rng)
        supervised=(j.square(act-y[idx]).mean() if ag.policy.continuous else
                    optax.softmax_cross_entropy_with_integer_labels(act,y[idx]).mean())
        est=(ag.est.apply(p['est'],mem,mask,rng,target=z[idx//t]) if ag.est else j.float32(0))
        if hasattr(ag, 'event_loss'):
            extra=ag.event_loss(p,mem,mask,x[idx//t])
            return supervised+est+extra,j.stack([supervised,est,extra])
        return supervised+est,j.stack([supervised,est])
    @jax.jit
    def update(par,st,pool,idx,offset):
        def one(c,args):
            p,state=c
            (v,aux),grad=jax.value_and_grad(loss,has_aux=True)(p,pool,args[0],key(s,args[1]+30000))
            changes,state=opt.update(grad,state,p)
            return (optax.apply_updates(p,changes),state),j.r_[v,aux]
        return jax.lax.scan(one,(par,st),(idx,j.arange(len(idx))+offset))
    rows=[];offset=0;source=0;noops=0
    signature=hashlib.sha256()
    def initialize(x,q):
        enc=Memory().init(key(s,71),j.zeros((1,1,x.shape[-1])))
        mem=j.zeros((1,1,32))
        mask=j.ones((1,1),bool)
        z=j.zeros((1,1,g.d)) if ag.est and not ag.aux else j.zeros((1,0,1))
        p=dict(polmem=enc,policy=ag.policy.init(key(s,72),mem,mask,j.zeros((1,q.shape[-1])),z))
        if ag.est:p['est']=ag.est.init(key(s,52),mem,mask,key(s,53),target=j.zeros((1,g.d)))
        return p
    def advance(par,st,pool,idx,offset,count,stage):
        steps=idx.size//64
        (par,st),v=update(par,st,pool,j.asarray(idx.reshape(steps,64),'i'),j.int32(offset))
        val,behavior,est,*extra=map(float,v.mean(0))
        assert np.isfinite(val)
        offset+=steps
        rows.append({'train/updates':offset,'train/loss':val,'train/action_loss':behavior,'train/context_loss':est,
                     'train/labels':count,'train/fresh_steps':source,'train/seconds':time.monotonic()-tic})
        if extra:rows[-1]['train/weighted_event_loss']=extra[0]
        write(path.with_suffix('.progress'),rows=rows)
        note(i,m,s,stage,offset,val,round(time.monotonic()-tic,2))
        return par,st,offset
    if online:
        # Obtain the input schema from the fixed source without using its labels.
        schema=g.schema if hasattr(g,'schema') else None
        if schema is None:
            temp=archive(g)
            schema=temp[:2]
        par=initialize(*schema)
    for stage in range(k):
        if order is not None:order.check()
        check(i)
        rng=np.random.default_rng([s,177,stage])
        ids=rng.permutation(g.ntrain)[:b]
        f=(np.arange(t)[None]+rng.random((b,t)))/t
        cache=inputs/f'stage{stage}.npz'
        if replay:
            with np.load(cache) as ar:piece=[ar[str(u)] for u in range(5)]
        else:
            if online:
                gather=roll(par,'train',ids,stage+1,0,s*10000+stage)
                x,q,y,_,start,end=compact(gather,targets[ids],h,stage+1)
                source+=int(end.sum())
            else:
                x,q,y,_,_,end=fixed
                x,q,y,end=x[ids],q[ids],y[ids],end[ids]
                if g.e in (80,81,82,88):
                    index=26 if g.e==80 else -1 if g.e==82 else -2
                    episodes=np.rint(q[:,:,index]*k).astype(int)
                    present=(np.arange(q.shape[1])<end[:,None])&(episodes==stage)
                    start=present.argmax(1)
                    end=start+present.sum(1)
                else:
                    start=np.full(b,stage*h)
                    end=start+h
            assert ((end-start)>=t).all(),(stage,min(end-start),t)
            offsets=(f*(end-start)[:,None]).astype('i')
            if i in REACH or i==194:  # H20 also has fractional stratum boundaries.
                assert np.all(end-start==h)
                offsets=reacher_times(offsets,h)
            chosen=start[:,None]+offsets
            assert (np.diff(chosen,axis=-1)>0).all()
            row=np.arange(b)[:,None]
            sel=lambda a:a[row,chosen].reshape(b*t,*a.shape[2:])
            piece=[x,sel(q),sel(y),targets[ids],chosen.reshape(-1).astype('i')]
            if online and (i in (177,178,189) or getattr(order,"cache_online",False)):write(cache,**{str(u):v for u,v in enumerate(piece)})
        if i in (177,195):noops+=int(np.sum(piece[2]==0))
        if stage==0:
            if not online:par=initialize(*piece[:2])
            st=opt.init(par)
            pool=[j.zeros((b*k,L,piece[0].shape[-1]),j.float32)]
            pool.extend(j.zeros((len(a)*k,*a.shape[1:]),a.dtype) for a in piece[1:])
        pool[0]=pool[0].at[b*stage:b*(stage+1),:piece[0].shape[1]].set(piece[0])
        for u,a in enumerate(piece[1:],1):
            pool[u]=pool[u].at[stage*len(a):(stage+1)*len(a)].set(a)
        count=(stage+1)*b*t
        steps=4000*(stage+1)//k-offset
        idx=np.r_[rng.permutation(b*t)+stage*b*t,rng.integers(count,size=64*steps-b*t)]
        rng.shuffle(idx)
        if order is not None and order.full:
            if stage < k-1:continue
            break
        signature.update(ids.tobytes()+idx.tobytes())
        par,st,offset=advance(par,st,pool,idx,offset,count,stage)
    if order is not None and order.full:
        for stage,idx in enumerate(order.batches):
            order.check()
            signature.update(idx.tobytes())
            par,st,offset=advance(par,st,pool,idx,offset,count,stage)
    assert offset==4000
    write(path.with_suffix('.coverage'),labels=count,assignment=signature.hexdigest(),noops=noops,
          available=source if online else 0 if replay else int(fixed[-1].sum()),
          parameters=sum(a.size for a in jax.tree.leaves(par)))
    save_model(path,par,rows,protocol)
    return par

def run(i,s,m):
    if i in REACH and REACH[i] not in (2,3):
        raise SystemExit('Reacher runs restricted to N=2,3 by user on 2026-12-21')
    if i==210:raise SystemExit('Use lake_replay.py for E210 shared histories')
    check(i)
    assert s in SEEDS and m in methods(i)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    if i in (177,195):
        from official_env import Alchemy
        g=Alchemy(s)
        g.schema=(np.empty((0,83)),np.empty((0,41)))
    else:
        from parity_world import make
        g=make(i,s)
    ag=Matched(g,m)
    params=train(g,i,s,m,ag)
    run_eval=g.make_roll(ag,False)
    es=evaluation_seed(i)
    for sp in splits(i):
        path=raw(i,s,m,sp)
        if path.exists():continue
        start=time.monotonic()
        batch=min(g.n,16 if g.k*g.h>8000 else 64 if g.k*g.h>2500 else 128)
        blocks=[]
        for j0 in range(0,g.n,batch):
            ix=np.arange(j0,min(j0+batch,g.n))
            blocks.append(run_eval(params,sp,ix,g.k,0,es+j0))
        r,c,y,l=(np.concatenate(x) for x in zip(*blocks))
        assert r.shape==(g.n,g.k) and np.isfinite(r).all() and np.isfinite(c).all()
        w=g.sets[sp]
        data={a:w[a] for a in ('world','starts','keys','source','pots','stones','slip') if a in w}
        if i in (177,195):data.update(g.extra)
        if i in REACH:data.update(progress=g.env[sp].progress)
        if g.e in (80,81):data.update(cost=c,budget=w.get('budget',np.zeros(g.n)))
        write(path,seed=s,method=m,eval_seed=es,split=sp,protocol=digest(plan_for(i)),reward=r,success=y,length=l,
              seconds=time.monotonic()-start,**data)
        note('saved',path.name)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100,sys.argv[3])
