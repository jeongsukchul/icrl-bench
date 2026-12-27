"""Matched supervision counts using the original HiddenRoute and Alchemy evaluators."""
import sys,time
import numpy as np
import jax
import jax.numpy as j
import optax
from length_spec import *
from evidence_spec import PLAN as OLD
from prefix_world import Game,key
from prefix_run import archive,compact,save_model,load_model
from prefix_model import Memory,encode
from evidence_agent import DirectMemory,augment
from evidence_run import scene,count

def selected(g,data,idx,k,fraction):
    x,q,y,_,_,end=data
    x,q,y=x[idx],q[idx],y[idx]
    live=np.arange(x.shape[1])<end[idx,None]
    use=live&(np.rint(q[:,:,-2]*g.k)==k)
    assert use.any(1).all()
    t=use.argmax(1)+(fraction*use.sum(1)).astype(int)
    row=np.arange(len(idx))
    assert use[row,t].all()
    ext=augment(g.e,g.k,x,q,live)
    # Keep only the causal prefix and one expert target from this episode.
    past=np.where((np.arange(x.shape[1])<t[:,None])[:,:,None],x,0.)
    return past,ext[row,t],y[row,t],t.astype('i')

def run(s,i):
    check(i)
    assert i in (175,176) and s in SEEDS
    assert len(jax.devices())>=1 and (jax.default_backend()=='cpu' or len(jax.devices())==1)
    e=81 if i==175 else 90
    g=Game(e,s)
    old=i-6 if i==175 else 171
    # Same sampler as E169/171. Override the evaluation seed only.
    scene(g,old,eval_seed=DESIGN[i][1])
    ag=DirectMemory(g)
    d=modeldir(i,s)
    fixed=archive(g)
    targets=g.target()
    gather=g.make_roll(ag,True)
    evaluate=g.make_roll(ag,False)
    length=g.k*g.h
    dim=fixed[0].shape[-1]
    qdim=fixed[1].shape[-1]+2*g.d
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    p0=dict(polmem=Memory().init(key(s,71),j.zeros((1,1,dim))),
            policy=ag.policy.init(key(s,72),j.zeros((1,1,32)),j.ones((1,1),bool),j.zeros((1,qdim)),j.zeros((1,0,1))))
    def loss(par,x,q,y,t):
        mem=encode(par['polmem'],x)
        a=ag.policy.apply(par['policy'],mem,j.arange(length)[None]<t[:,None],q,j.zeros((len(t),0,1)))
        return ((a-y)**2).mean() if e==81 else optax.softmax_cross_entropy_with_integer_labels(a,y).mean()
    @jax.jit
    def update(par,st,pool,start,n):
        def one(c,it):
            p,o=c
            rows=jax.random.randint(key(s,it+300),(64,),0,n)
            v,grad=jax.value_and_grad(loss)(p,*[x[rows] for x in pool])
            changes,o=opt.update(grad,o,p)
            return (optax.apply_updates(p,changes),o),v
        return jax.lax.scan(one,(par,st),start+j.arange(100))
    high=128 if e==81 else 512
    def init_pool(size):
        return (np.zeros((size,length,dim),'f'),np.zeros((size,qdim),'f'),
                np.zeros((size,2),'f') if e==81 else np.zeros(size,'i'),np.zeros(size,'i'))
    def train(m):
        path=d/(m+'.msgpack')
        if path.with_suffix('.json').exists():return load_model(path,PLAN)
        start=time.monotonic()
        replay=m=='DPTReplay'
        online=m.startswith('ASTEROID')
        size=32 if m.endswith('Low') else high
        pool=init_pool(size*g.k)
        if replay:
            with np.load(d/'student.npz') as f:
                for jx,a in enumerate(pool):a[:]=f[str(jx)]
        par=p0
        st=opt.init(par)
        rows=[]; used=[]; fresh=0; offset=0
        device=jax.device_put(pool)
        for k in range(g.k):
            check(i)
            rng=np.random.default_rng([s,e,k,733])
            ids=rng.permutation(g.ntrain)[:size]
            used.extend(ids.tolist())
            frac=rng.random(size)
            if not replay:
                if online:
                    piece=compact(gather(par,'train',ids,k+1,0,10000*s+k+1),targets[ids],g.h,k+1)
                    fresh+=int(piece[-1].sum())
                    chosen=selected(g,piece,np.arange(size),k,frac)
                else:chosen=selected(g,fixed,ids,k,frac)
                for arr,chunk in zip(pool,chosen):
                    dest=arr[k*size:(k+1)*size]
                    if arr.ndim==3:dest[:,:chunk.shape[1]]=chunk
                    else:dest[:]=chunk
                device=tuple(jax.lax.dynamic_update_slice_in_dim(a,j.asarray(b[k*size:(k+1)*size]),k*size,0)
                             for a,b in zip(device,pool))
            n=(k+1)*size if not replay else size*g.k
            while offset<4000*(k+1)//g.k:
                (par,st),v=update(par,st,device,j.int32(offset),j.int32(n))
                val=float(v.mean())
                assert np.isfinite(val)
                offset+=100
                rows.append({'train/updates':offset,'train/loss':val,'train/labels':n,'train/fresh_steps':fresh,
                             'train/seconds':time.monotonic()-start})
            write(path.with_suffix('.progress'),rows=rows)
        if m=='ASTEROIDHigh':write(d/'student.npz',**{str(k):a for k,a in enumerate(pool)})
        unique=np.unique(g.sets['train']['world'][used],axis=0)
        write(path.with_suffix('.coverage'),unique=len(unique),calculated=fresh if online else 0 if replay else int(fixed[-1].sum()),
              labels=len(used),index=used,known=int(pool[1][:,-g.d:].any(1).sum()))
        save_model(path,par,rows,PLAN)
        note(i,s,m,'trained',offset,len(used),fresh,round(time.monotonic()-start,2))
        return par
    for m in ('DPTMemory','ASTEROIDMemory',*MATCH[:5]):
        check(i)
        par=train(m) if m in MATCH[:5] else load_model(modeldir(old,s)/(m+'.msgpack'),OLD)
        for sid,sp in enumerate(SPLITS):
            path=raw(i,s,m,sp)
            if path.exists():continue
            t=time.monotonic()
            portions=[evaluate(par,sp,np.arange(a,min(g.n,a+256)),g.k,0,g.es+sid+2*a) for a in range(0,g.n,256)]
            r,c,y,l=[np.concatenate(a) for a in zip(*portions)]
            extra=dict(cost=c,budget=np.zeros(g.n)) if e==81 else {}
            write(path,method=m,protocol=digest(PLAN),eval_seed=g.es,seed=s,split=sp,reward=r,success=y,length=l,
                  seconds=time.monotonic()-t,nparams=count(par),**extra,**g.sets[sp])
            note(i,s,m,sp,'saved',round(time.monotonic()-t,2))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
