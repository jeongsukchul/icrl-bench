"""Train a shared estimator per family, replay with four causal reveal modes."""
import sys,time
import jax
import jax.numpy as j
import numpy as np
import optax
from partial_spec import *
from partial_agent import public,Partial,Roll
from control_run import Game,params
from prefix_world import key
from prefix_run import save_model,load_model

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

def prepare(i,s):
    src=SOURCE[i]
    path=modeldir(src,s)/'attempts.npz'
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:
        assert f['protocol']==digest(out(src)/'registered.md')
        ids=f['index']
        x,l,t=f['x'],f['length'],f['target']
    g=Game(ENV[i],s)
    assert len(set(ids))==384
    np.testing.assert_allclose(t,g.target()[ids],atol=1.e-6)
    w=j.empty((0,g.d))
    if i==140:
        a,b=[g.expert['context'][z] for z in ('Dense_0','Dense_1')]
        rs=g.rules['train']
        r,goal=rs.rules[ids],rs.goal[ids]
        def tokens(v):return jax.nn.one_hot(v,16).reshape(*v.shape[:-1],-1)
        h=jax.nn.relu(tokens(r)@a['kernel']+a['bias'])
        h=(h*(r[...,:1]!=0)).sum(-2)
        w=b['kernel'][:-48]
        p=tokens(goal)@w+h@b['kernel'][-48:]+b['bias']
        np.testing.assert_allclose(j.tanh(p),t,atol=2.e-5)
        np.testing.assert_array_equal(np.rint(x[:,0,0,-goal.shape[1]-10:-10]*15),goal)
        t=p
    for sid,sp in enumerate(SPLITS):
        if i==137:
            from reward_transfer import route
            g.sets[sp]=route(test(i),sp)
        elif i==138:
            world,b,k=map(np.asarray,g.dp.scenarios(test(i),11+sid,g.n,sp))
            g.sets[sp]=dict(world=world,budget=b,keys=k)
    return g,tuple(map(j.asarray,(x,l,t,w)))

def train(i,g,est,bank):
    s=g.s
    x,l,t,w=bank
    def step(weights,data,it):
        x,l,t,w=data
        a,b,c,d=jax.random.split(key(s,it+31000),4)
        ix=jax.random.randint(a,(32,),0,len(x))
        n=jax.random.randint(b,(32,),0,g.k)
        mode=jax.random.randint(c,(32,1),1,4)
        data=public(g.e,x[ix],l[ix],n,w)
        return est.apply(weights,data,mode,d,t[ix])
    data=public(g.e,x[:2],l[:2],j.arange(2),w)
    init=est.init(key(s,51),data,1,key(s,52),t[:2])
    return fit(i,s,'Fit'+est.head,init,step,bank,2000)

def run(i,s):
    check(i)
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(i,s).mkdir(exist_ok=True,parents=True)
    g,bank=prepare(i,s)
    actor=params(CTRL[i],s,'Adapt')
    width=bank[0].shape[-1]
    for h in HEADS:
        est=Partial(h,g.d,i==140)
        weights=train(i,g,est,bank)
        runner=g.make_roll(Roll(g,est,width),False)
        p=dict(est=weights,goal=bank[-1],actor=actor)
        for a in arms(i):
            mode=dict(Whole=1,Free=0,Write=1,Input=2,Cond=3)[a]
            m=a+h
            for sid,sp in enumerate(SPLITS):
                check(i)
                path=result(i,s,m,sp)
                if path.exists():continue
                start=time.monotonic()
                size=min(g.n,64 if g.k*g.h>=3000 else 256)
                batches=[]
                for b in range(0,g.n,size):
                    ix=np.arange(b,min(g.n,b+size))
                    batches.append(runner(p,sp,ix,g.k,mode,test(i)+sid+b*2))
                r,c,y,l,z,x=(np.concatenate(t) for t in zip(*batches))
                assert np.isfinite(r).all() and np.isfinite(z).all()
                np.testing.assert_allclose(x[..., -1].sum(2)*(15 if i==136 else 1),r,atol=1.e-4)
                scene={k:v for k,v in g.sets[sp].items() if k in ('world','keys','starts','order','budget')}
                if i in (137,138):
                    np.testing.assert_allclose(x[..., -3].sum(2),c,rtol=1.e-5)
                    scene.setdefault('budget',np.zeros(g.n))
                    scene.update(cost=c,step_cost=x[..., -3])
                for direct in DIRECT:
                    with np.load(result(i,s,direct,sp)) as f:
                        for k,v in scene.items():
                            if k not in ('cost','step_cost'):np.testing.assert_array_equal(f[k],v)
                mask=z[:,:,:g.d].astype(bool)
                code=z[:,:,g.d:]
                if i!=140:
                    assert not mask[:,0].any() and (mask[:,1:]>=mask[:,:-1]).all()
                    if mode:
                        np.testing.assert_array_equal(code[:,1:][mask[:,:-1]],code[:,:-1][mask[:,:-1]])
                        with np.load(result(i,s,'Free'+h,sp)) as f:
                            unrevealed=~f['mask'].any(2)
                            for k,v in [('reward',r),('length',l),('executed',code)]:
                                np.testing.assert_allclose(v[unrevealed],f[k][unrevealed],atol=1e-6)
                write(path,method=m,seed=s,task=g.e,eval_seed=test(i),protocol=digest(PLAN),split=sp,
                      reward=r,success=y,length=l,mask=mask,executed=code,step_reward=x[...,-1],**scene)
                note(i,s,m,sp,'saved',round(time.monotonic()-start,2))
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1]))
