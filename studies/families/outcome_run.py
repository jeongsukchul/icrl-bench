"""Controlled adapter fits on common history, with closed-loop evaluation."""
import sys,time,json
import numpy as np
import jax
import jax.numpy as j
import optax
from outcome_spec import *
from outcome_bank import bankpath
from outcome_memory import Adapter,MemoryAgent,adapted
from control_run import Game,params
from prefix_model import Agent,Estimator
from prefix_run import save_model,load_model
from prefix_world import key
from reward_transfer import route
from reward_fit import net,model

def train(i,s,head,est,w,bank,init):
    e=ENV[i]
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    def loss(a,p,x,z,l,n,mode,k,target):
        mem,mask=adapted(p['estmem'],a,x,z,l,n,mode,k,e)
        return est.apply(p['est'],mem,mask,k,target=target)
    @jax.jit
    def block(state,p,data,mode,start):
        def one(c,it):
            a,st=c
            ix=jax.random.randint(key(s,it+10),(32,),0,384)
            n=jax.random.randint(key(s,it+2000),(32,),1,20)
            x,z,l,t=(v[ix] for v in data)
            v,grad=jax.value_and_grad(loss)(a,p,x,z,l,n,mode,key(s,it+4000),t)
            du,st=opt.update(grad,st,a)
            return (optax.apply_updates(a,du),st),v
        return jax.lax.scan(one,state,start+j.arange(100))
    for arm in fitted(i):
        check(i)
        path=modeldir(i,s)/(arm+head+'.msgpack')
        if path.with_suffix('.json').exists():
            load_model(path,PLAN)
            continue
        start=time.monotonic()
        state=(init,opt.init(init))
        logs=[]
        for it in range(0,1000,100):
            check(i)
            state,vals=block(state,w,bank,j.int32(ARMS.index(arm)),j.int32(it))
            loss_value=float(vals.mean())
            assert np.isfinite(loss_value)
            logs.append({'train/updates':it+100,'train/loss':loss_value,'train/seconds':time.monotonic()-start})
            if it in (400,900):
                assert all(np.isfinite(np.array(t)).all() for t in jax.tree.leaves(state[0]))
                save_model(path if it==900 else path.with_stem(path.stem+'500'),state[0],logs,PLAN)
                note(i,s,arm+head,it+100,loss_value,round(time.monotonic()-start,1))

def prepare(i,s):
    path=bankpath(i,s)
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:
        assert f['protocol']==digest(PLAN)
        data=tuple(j.asarray(f[a]) for a in ('x','z','length','target'))
        ids=f['index']
    g=Game(ENV[i],s)
    assert len(set(ids))==384
    np.testing.assert_array_equal(data[-1],g.target()[ids])
    for sid,sp in enumerate(SPLITS):
        if i==130:g.sets[sp]=route(TEST[i],sp)
        else:
            w,b,k=map(np.asarray,g.dp.scenarios(TEST[i],11+sid,g.n,sp))
            g.sets[sp]=dict(world=w,budget=b,keys=k)
    levels=[set(map(bytes,np.asarray(g.sets[sp]['world'],'f'))) for sp in ('train',*SPLITS)]
    assert all(len(x)==256 for x in levels[1:])
    assert sum(map(len,levels))==len(set.union(*levels))
    width=data[0].shape[-1]
    init=Adapter().init(key(s,3),j.zeros((1,width+2*g.d+5)))
    return g,data,width,init

def run(i,s):
    check(i)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    g,data,width,init=prepare(i,s)
    e=g.e
    actor=params(e+12,s,'Adapt')
    for head in HEADS:
        note('train',i,s,head)
        train(i,s,head,net(e,head),model(e,s,head),data,init)
    for head in ('direct','Point',*HEADS):
        if head=='direct':
            agent=Agent('DPT',g.d,g.a,True,1500)
            arms=DIRECT
        else:
            point=head=='Point'
            est=Estimator(head,g.d) if point else net(e,head)
            agent=MemoryAgent(g,est,width)
            base=load_model(modeldir(e,s)/'FitPointFull.msgpack') if point else model(e,s,head)
            arms=ARMS[:2] if point else ARMS
        roll=g.make_roll(agent,False)
        for arm in arms:
            if head=='direct':
                method,mode,p=arm,0,load_model(modeldir(e,s)/(arm+'.msgpack'))
            else:
                method,mode=arm+head,ARMS.index(arm)
                src={'G':'E','J':'F'}.get(arm,arm)
                a=load_model(modeldir(i,s)/(src+head+'.msgpack'),PLAN) if src in fitted(i) else init
                p=dict(base,adapter=a,actor=actor)
            for sid,sp in enumerate(SPLITS):
                check(i)
                path=raw(i,s,method,sp)
                if path.exists():continue
                start=time.monotonic()
                r,c,y,l,*rest=roll(p,sp,np.arange(g.n),20,mode,TEST[i]+sid)
                assert np.isfinite(r+c).all() and np.array_equal(r,y)
                extra={}
                if rest:
                    z,x=rest
                    assert np.isfinite(z).all()
                    np.testing.assert_allclose(x[..., -1].sum(2),r)
                    np.testing.assert_allclose(x[..., -3].sum(2),c,rtol=1.e-5)
                    extra=dict(proposed=z[:,:,:g.d],executed=z[:,:,g.d:],xy=x[..., -5:-3],
                               step_cost=x[..., -3],step_reward=x[..., -1])
                write(path,method=method,seed=s,task=e,eval_seed=TEST[i],protocol=digest(PLAN),split=sp,
                      reward=r,cost=c,success=y,length=l,**extra,**dict({'budget':np.zeros(g.n)},**g.sets[sp]))
                note(i,s,method,sp,'saved',round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1]))
