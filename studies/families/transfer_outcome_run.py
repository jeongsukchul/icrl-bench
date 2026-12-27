"""Match the E130 adapter intervention across non-cost tasks."""
import sys,time
import numpy as np
import jax
import jax.numpy as j
import optax
from transfer_outcome_spec import *
from transfer_outcome_agent import Adapter, Attempts, memory
from prefix_model import Estimator,Memory,encode
from control_run import Game,params
from prefix_world import key
from prefix_run import save_model,load_model,archive,sample
from reward_fit import Density,model

def network(g,h):
    return Estimator(h,g.d) if h in ('Point','FM') else Density(g.d,1 if h=='Gaussian' else 4)

def fit(i,s,m,init,step,data,steps):
    path=modeldir(i,s)/(m+'.msgpack')
    if path.with_suffix('.json').exists():return load_model(path,PLAN)
    start=time.monotonic()
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    @jax.jit
    def block(state,data,offset):
        def one(c,it):
            a,st=c
            val,grad=jax.value_and_grad(step)(a,data,it)
            du,st=opt.update(grad,st,a)
            return (optax.apply_updates(a,du),st),val
        return jax.lax.scan(one,state,offset+j.arange(100))
    state=(init,opt.init(init))
    logs=[]
    for it in range(0,steps,100):
        check(i)
        state,loss=block(state,data,j.int32(it))
        v=float(loss.mean())
        assert np.isfinite(v)
        logs.append({'train/updates':it+100,'train/loss':v,'train/seconds':time.monotonic()-start})
        if (it+100)%500==0:
            assert all(np.isfinite(np.array(a)).all() for a in jax.tree.leaves(state[0]))
            save_model(path if it+100==steps else path.with_stem(m+str(it+100)),state[0],logs,PLAN)
            note(i,s,m,it+100,v,round(time.monotonic()-start,1))
    return state[0]

def base_weights(i,g):
    s=g.s
    p={'Point':load_model(modeldir(g.e,s)/'FitPointFull.msgpack')}
    if i in (132,133):
        return dict(p,**{h:model(g.e,s,h) for h in HEADS})
    if all((modeldir(i,s)/('Fit'+h+'.json')).exists() for h in HEADS):
        return dict(p,**{h:load_model(modeldir(i,s)/('Fit'+h+'.msgpack'),PLAN) for h in HEADS})
    data=jax.device_put(archive(g))
    x,mask,_,target,_=sample(data,key(s,500),8)
    w=Memory().init(key(s,51),x)
    for head in HEADS:
        est=network(g,head)
        init=dict(estmem=w,est=est.init(key(s,52),encode(w,x),mask,key(s,500),target=target))
        def step(a,bank,it):
            u,v,_,z,_=sample(bank,key(s,it+300),bank[0].shape[1])
            return est.apply(a['est'],encode(a['estmem'],u),v,key(s,it+7000),target=z)
        p[head]=fit(i,s,'Fit'+head,init,step,data,2000)
    return p

def collect(i,g,base,actor,init,width):
    s=g.s
    path=modeldir(i,s)/'attempts.npz'
    if not path.exists():
        ids=np.random.default_rng(130000+s).choice(g.ntrain,384,replace=False)
        chunks=[]
        for h,ix in zip(HEADS,ids.reshape(3,128)):
            check(i)
            roll=g.make_roll(Attempts(g,network(g,h),width),False)
            for group in np.array_split(ix,2 if i==134 else 1):
                r,_,y,l,z,x=roll(dict(base[h],adapter=init,actor=actor),'train',group,g.k,1,130000+s)
                assert np.isfinite(z).all() and np.isfinite(x).all()
                np.testing.assert_allclose(x[..., -1].sum(2)*(15 if i==132 else 1),r,atol=1e-4)
                chunks.append((x,z,l))
                note('bank',i,s,h,l.sum(),x.shape)
        x,z,l=(np.concatenate(v) for v in zip(*chunks))
        write(path,x=x,z=z,length=l,index=ids,target=g.target()[ids],protocol=digest(PLAN))
        path.with_suffix('.sha').write_text(digest(path))
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:
        assert f['protocol']==digest(PLAN) and len(set(f['index']))==384
        np.testing.assert_allclose(f['target'],g.target()[f['index']],atol=1e-6)
        return tuple(j.asarray(f[a]) for a in ('x','z','length','target'))

def train(i,g,base,bank,init):
    s=g.s
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    for h in HEADS:
        est=network(g,h)
        p=base[h]
        def loss(a,data,it,mode):
            ix=jax.random.randint(key(s,it+10),(32,),0,len(data[0]))
            n=jax.random.randint(key(s,it+2000),(32,),1,g.k)
            x,z,l,t=(v[ix] for v in data)
            v,mask=memory(p['estmem'],a,x,z,l,n,mode,key(s,it+6000),g.e)
            return est.apply(p['est'],v,mask,key(s,it+4000),target=t)
        @jax.jit
        def block(state,data,offset,mode):
            def one(c,it):
                a,st=c
                val,grad=jax.value_and_grad(loss)(a,data,it,mode)
                du,st=opt.update(grad,st,a)
                return (optax.apply_updates(a,du),st),val
            return jax.lax.scan(one,state,offset+j.arange(100))
        for arm in fits(i):
            path=modeldir(i,s)/(arm+h+'.msgpack')
            if path.with_suffix('.json').exists():
                load_model(path,PLAN)
                continue
            state=(init,opt.init(init))
            start=time.monotonic()
            logs=[]
            for it in range(0,1000,100):
                check(i)
                state,values=block(state,bank,j.int32(it),j.int32(ARMS.index(arm)))
                v=float(values.mean())
                assert np.isfinite(v)
                logs.append({'train/updates':it+100,'train/loss':v,'train/seconds':time.monotonic()-start})
                if it in (400,900):
                    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(state[0]))
                    save_model(path if it==900 else path.with_stem(path.stem+'500'),state[0],logs,PLAN)
                    note(i,s,arm+h,it+100,v,round(time.monotonic()-start,1))

def run(i,s):
    check(i)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(i,s).mkdir(exist_ok=True,parents=True)
    g=Game(ENV[i],s)
    actor=params(CTRL[i],s,'Adapt')
    base=base_weights(i,g)
    width=base['Point']['estmem']['params']['Dense_1']['kernel'].shape[0]
    init=Adapter().init(key(s,3),j.zeros((1,width+2*g.d+1)))
    bank=collect(i,g,base,actor,init,width)
    train(i,g,base,bank,init)
    del bank
    for h in ('Point',*HEADS):
        runner=g.make_roll(Attempts(g,network(g,h),width),False)
        for a in (ARMS[:2] if h=='Point' else arms(i)):
            src={'G':'E','J':'F'}.get(a,a)
            m=a+h
            adapter=load_model(modeldir(i,s)/(src+h+'.msgpack'),PLAN) if src in fits(i) else init
            p=dict(base[h],actor=actor,adapter=adapter)
            for sid,sp in enumerate(SPLITS):
                check(i)
                path=result(i,s,m,sp)
                if path.exists():continue
                start=time.monotonic()
                size=min(g.n,64 if g.k*g.h>=3000 else 256)
                batches=[]
                for b in range(0,g.n,size):
                    ix=np.arange(b,min(g.n,b+size))
                    batches.append(runner(p,sp,ix,g.k,ARMS.index(a),g.es+sid+b*2))
                r,_,y,l,z,x=(np.concatenate(t) for t in zip(*batches))
                assert np.isfinite(r).all() and np.isfinite(z).all()
                np.testing.assert_allclose(x[..., -1].sum(2)*(15 if i==132 else 1),r,atol=1.e-4)
                scene={k:v for k,v in g.sets[sp].items() if k in ('world','keys','starts','order')}
                for direct in DIRECT:
                    with np.load(result(i,s,direct,sp)) as f:
                        for k,v in scene.items():np.testing.assert_array_equal(f[k],v)
                write(path,method=m,seed=s,task=g.e,eval_seed=g.es,protocol=digest(PLAN),split=sp,
                      reward=r,success=y,length=l,proposed=z[:,:,:g.d],executed=z[:,:,g.d:],
                      step_reward=x[...,-1],**scene)
                note(i,s,m,sp,'saved',round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1]))
