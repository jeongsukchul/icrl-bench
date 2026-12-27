"""One registered task and seed. Checkpoint each component and save paired arrays."""
import sys,time,os,json
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import serialization
from prefix_spec import *
from prefix_model import Memory, Agent, encode, draw
from prefix_world import Game,key

def compact(data,goal,h,last=0):
    x,q,y,v=data
    valid=np.asarray(v,bool)
    length=valid.sum(1)
    t=int(length.max())
    assert np.all(length>0)
    start=valid[:,:(last-1)*h].sum(1) if last else np.zeros_like(length)
    assert np.all(start<length)
    def pack(a):
        b=np.zeros((len(x),t,*a.shape[2:]),np.float32 if a.dtype.kind=='f' else np.int32)
        for i,l in enumerate(length):b[i,:l]=a[i,valid[i]]
        return b
    return (pack(x),pack(q),pack(y),np.asarray(goal,np.float32),start.astype('i'),length.astype('i'))

def archive(game):
    e=game.e
    if e==80:
        from commit_direct import offline
        x,q,y,v,_=offline(game.s)
        # commit_direct orders post fields as cost, done, xy, action, reward.
        x=np.concatenate((q,x[:,:,31:33],x[:,:,29:31],x[:,:,27:28],x[:,:,28:29],x[:,:,-1:]),-1)
        if getattr(game,"reveal_corners",False):
            z=game.target().copy()
            z[:,:2]=np.abs(z[:,:2])
            q=np.concatenate((q,np.broadcast_to(z[:,None],(*q.shape[:2],18))),-1)
            x=np.concatenate((q,x[:,:,27:]),-1)
        return compact((x,q,y,v),game.target(),game.h)
    if e==89:
        from prefix_physics import push_data
        return push_data(game)
    collect=game.make_roll(None,True,True)
    batch=64 if e in ROOM else min(256,game.ntrain)
    outputs=[]
    for i in range(0,game.ntrain,batch):
        ix=np.arange(i,min(i+batch,game.ntrain))
        outputs.append(collect(None,'train',ix,game.k,0,game.s*1000+i))
    return compact(tuple(np.concatenate(x) for x in zip(*outputs)),game.target(),game.h)

def batch_at(data,rows,ts,L):
    x,q,y,z,lo,end=data
    idx=ts[:,None]+j.arange(-L,0)
    visible=idx>=0
    hist=x[rows[:,None],idx.clip(0)]
    return j.where(visible[:,:,None],hist,0),visible,q[rows,ts],z[rows],y[rows,ts]

def sample(data,rng,L,limit=None):
    i,t=jax.random.split(rng)
    rows=jax.random.randint(i,(64,),0,len(data[0]) if limit is None else limit)
    ts=jax.random.randint(t,(64,),data[-2][rows],data[-1][rows])
    return batch_at(data,rows,ts,L)

def save_model(path,params,rows,spec=SPEC):
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(serialization.to_bytes(jax.device_get(params)))
    tmp.replace(path)
    write(path.with_suffix('.json'),sha=digest(path),rows=rows,protocol=digest(spec))

def load_model(path,spec=SPEC):
    m=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==m['sha'] and digest(spec)==m['protocol']
    return jax.tree.map(j.asarray,serialization.msgpack_restore(path.read_bytes()))

def train(g,ag,cond,data,method,est_params,estimator=False,*,save_dir=None,prepare_piece=None):
    e,s=g.e,g.s
    spec=getattr(g,'protocol',SPEC)
    name=method+cond
    path=(save_dir or modeldir(e,s))/(name+'.msgpack')
    if path.with_suffix('.json').exists():return load_model(path,spec)
    online=method=='ASTEROID'
    n=2000 if estimator else 4000
    start=time.monotonic()
    L=ag.length
    k=key(s,500 if estimator else 700)
    x,m,q,z,y=sample(data,k,min(8,L))
    def init_memory(i):
        w=Memory().init(key(s,i),x)
        return w,encode(w,x)
    if estimator:
        w,v=init_memory(51)
        net=ag.est.init(key(s,52),v,m,k,target=z,x=x)
        params=dict(estmem=w,est=net)
    else:
        w,v=init_memory(71)
        codes=j.zeros((64,0,1)) if ag.est is None and not hasattr(ag,'training_codes') else j.zeros((64,ag.count,20 if method=='HT' else g.d))
        net=ag.policy.init(key(s,72),v,m,q,codes)
        params=dict(polmem=w,policy=net)

    def loss(p,frozen,b,r):
        x,mask,q,z,y=b
        if estimator:
            return ag.est.apply(p['est'],encode(p['estmem'],x),mask,r,target=z,x=x)
        mem=encode(p['polmem'],x)
        eps=jax.random.normal(r,(len(x),ag.count,g.d))
        codes=draw(ag.est,frozen.get('est'),encode(frozen['estmem'],x) if ag.est else x,
                   mask,r,ag.count,eps)
        if hasattr(ag,"training_codes"):codes=ag.training_codes(q,z)
        logits=ag.policy.apply(p['policy'],mem,mask,q,codes)
        return (j.square(logits-y).mean() if ag.policy.continuous else
                optax.softmax_cross_entropy_with_integer_labels(logits,y).mean())

    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    state=opt.init(params)
    @jax.jit
    def update(params,state,frozen,data,it,limit):
        def one(c,i):
            p,st=c
            b=sample(data,key(s,i+300),min(L,data[0].shape[1]),limit)
            val,grad=jax.value_and_grad(loss)(p,frozen,b,key(s,i+7000))
            u,st=opt.update(grad,st,p)
            return (optax.apply_updates(p,u),st),val
        return jax.lax.scan(one,(params,state),it)
    rows=[]
    rounds=g.k if online else 1
    if online:
        run=g.make_roll(ag,True)
        size=min(g.ntrain,32)
        rng=np.random.default_rng([s,e,221])
        # Pad trajectories to the largest trial shape. Never sample padding.
        pool=[np.zeros((rounds*size,g.k*g.h,*v.shape[2:]),v.dtype) for v in data[:3]]
        pool+=[np.zeros((rounds*size,*v.shape[1:]),v.dtype) for v in data[3:]]
        device=list(jax.device_put(tuple(pool)))
        del pool
        targets=g.target()
    fresh=labels=offset=0
    for step in range(1,rounds+1):
        if online:
            ix=rng.choice(g.ntrain,size,replace=False)
            piece=compact(run(params,'train',ix,step,0,10000*s+step),targets[ix],g.h,step)
            if prepare_piece is not None:piece=prepare_piece(piece)
            fresh+=int(piece[-1].sum())
            labels+=int((piece[-1]-piece[-2]).sum())
            startrow=size*(step-1)
            for i,v in enumerate(piece):
                device[i]=jax.lax.dynamic_update_slice(device[i],j.asarray(v),(startrow,)+(0,)*(v.ndim-1))
            # Sampling from the accumulated set only; fixed size avoids K compilations.
            limit=step*size
            current=tuple(device)
        else:
            labels=int(data[-1].sum())
            current=data
            limit=len(data[0])
        end=n*step//rounds
        while offset<end:
            if spec==SPEC:check(e)
            else:g.check()
            stop=min(offset+100,end)
            (params,state),val=update(params,state,est_params,current,j.arange(offset,stop),j.int32(limit))
            val=float(val.mean())
            assert np.isfinite(val)
            offset=stop
            row={'train/updates':offset,'train/loss':val,'train/seconds':time.monotonic()-start,
                 'train/labels':labels,'train/fresh_steps':fresh}
            rows.append(row)
            note(e,s,name,row)
            write(path.with_suffix('.progress'),rows=rows)
    assert offset==n
    save_model(path,params,rows,spec)
    return params

def evaluate(g,ag,b,c,params,sp,mode,runner):
    e,s=g.e,g.s
    m=b+c+mode
    target=raw(e,s,m,sp)
    if target.exists():return
    check(e)
    t=time.monotonic()
    n=g.n
    size=min(n,32 if g.k*g.h>=8000 else 64 if g.k*g.h>=3000 else 256)
    if e==89:size=n
    parts=[]
    for i in range(0,n,size):
        ix=np.arange(i,min(i+size,n))
        parts.append(runner(params,sp,ix,g.k,{'':0,'Hold':1,'Z':2}[mode],g.es+SPLITS.index(sp)+i*2))
    r,cost,y,length=(np.concatenate(block) for block in zip(*parts))
    assert np.isfinite(r).all() and np.isfinite(cost).all() and np.all((length>0)&(length<=g.h))
    assert r.shape==(g.n,g.k)
    world=g.sets[sp]
    info={name:world[name] for name in ('world','keys','starts','order') if name in world}
    if e in (80,81):info.update(cost=cost,budget=world.get('budget',np.zeros(n)))
    if mode:
        with np.load(raw(e,s,b+c,sp)) as ref:
            before=(np.cumsum(ref['success'],1)-ref['success'])==0
            for k,v in [('reward',r),('success',y),('length',length)]:
                np.testing.assert_allclose(v[before],ref[k][before],atol=1e-5)
    write(target,seed=s,method=m,eval_seed=g.es,split=sp,protocol=digest(SPEC),reward=r,
          success=y,length=length,seconds=time.monotonic()-t,**info)
    note('saved',target.name,round(time.monotonic()-t,2))

def run(e,s,b,condition):
    assert s in SEEDS and b in bases(e)
    check(e)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(e,s).mkdir(exist_ok=True,parents=True)
    g=Game(e,s)
    data=jax.device_put(archive(g))
    note('archive',e,s,[v.shape for v in data])
    for c in cases(e):
        if condition!='both' and c!=condition:continue
        ag=Agent(b,g.d,g.a,e in CONT,g.l if c=='Short' else g.k*g.h)
        frozen={}
        if ag.est:
            frozen=train(g,ag,c,data,'Fit'+ag.kind,{},True)
        params={**train(g,ag,c,data,b,frozen),**frozen}
        runner=g.make_roll(ag,False)
        for v in variants(e,b,c):
            for sp in SPLITS:evaluate(g,ag,b,c,params,sp,v,runner)
        jax.clear_caches()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('seed',type=int)
    parser.add_argument('e',type=int)
    parser.add_argument('method')
    parser.add_argument('condition',nargs='?',default='both')
    args=parser.parse_args()
    run(args.e,args.seed%100,args.method,args.condition)
