"""One task and seed. P0 and P1 have disjoint evaluation randomness."""
import sys,time,json
import numpy as np
import jax
import jax.numpy as j
from evidence_spec import *
from evidence_agent import Content,snapshot
from partial_spec import PLAN as PARTIAL
from partial_agent import Partial
from prefix_run import load_model,Agent
from control_run import Game,params

def scene(g,i,*,eval_seed=None):
    es=test(i) if eval_seed is None else eval_seed
    rng=np.random.default_rng(es)
    if g.e==90:
        seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
        grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
    for sid,sp in enumerate(SPLITS):
        if g.e==90:
            d=dict(world=np.tile(np.arange(48),32),order=np.repeat([seq,grouped][sid],48,axis=0))
        elif g.e==80:
            w,b,k=map(np.asarray,g.dp.scenarios(es,11+sid,g.n,sp))
            d=dict(world=w,budget=b,keys=k)
        elif g.e==81:
            from reward_transfer import route
            d=route(es,sp)
        else:
            seed=es+10000*(1+sid)
            rng=np.random.default_rng(seed)
            env=g.env[sp]
            env.starts=np.random.default_rng(seed+23).uniform(-1,1,(g.n,g.k,2))
            t=rng.uniform(-np.pi,np.pi,(g.n,3))
            r=np.sqrt(rng.uniform(.15**2 if sid else 0,.195**2,t.shape))
            env.task=np.stack([r*np.cos(t),r*np.sin(t)],1).transpose(0,2,1).astype('f').copy()
            env.z=env.task.reshape(g.n,6)/.195
            d=dict(world=env.task,starts=env.starts)
        g.sets[sp]=d
    g.es=es

def donors(i,g):
    path=modeldir(SOURCE[source(i)],g.s)/'attempts.npz'
    assert digest(path)==path.with_suffix('.sha').read_text()
    with np.load(path) as f:
        x=f['x']
        dv,dm=snapshot(g.e,x,f['length'])
        bins=(g.sets['train']['budget'][f['index']].reshape(len(x))//5 if g.e==80 else np.zeros(len(x)))
    return x.shape[-1],dict(dv=dv,dm=dm,dbin=bins)

def count(p):return sum(int(x.size) for x in jax.tree.leaves(p))

def run_eval(i,g,m,runner,p,mode=0,kind='direct'):
    s=g.s
    for sid,sp in enumerate(SPLITS):
        check(i)
        path=result(i,s,m,sp)
        if path.exists():
            with np.load(path) as f:assert f['protocol']==digest(PLAN)
            continue
        start=time.monotonic()
        fields=dict(g.sets[sp])
        blocks=[]
        for a in range(0,g.n,256):
            ix=np.arange(a,min(a+256,g.n))
            par=p
            if kind=='content':
                rng=np.random.default_rng([test(i),sid,a,111])
                bins=fields['budget'][ix]//5 if g.e==80 else np.zeros(len(ix))
                par={**p,'bin':bins,'draw':rng.random((len(ix),g.k,len(p['dv'])),dtype='f')}
            blocks.append(runner(par,sp,ix,g.k,mode,test(i)+sid+a*2))
        r,c,y,l,*rest=(np.concatenate(t) for t in zip(*blocks))
        assert np.isfinite(r).all() and np.isfinite(c).all()
        if g.e in (80,81):
            fields.setdefault('budget',np.zeros(g.n))
            fields.update(cost=c)
        if rest:
            z,x=rest
            np.testing.assert_allclose(x[..., -1].sum(2)*(15 if g.e==90 else 1),r,atol=2e-4)
            fields['step_reward']=x[...,-1]
            if g.e in (80,81):
                np.testing.assert_allclose(x[..., -3].sum(2),c,rtol=1.e-5)
                fields['step_cost']=x[...,-3]
            v,mask=snapshot(g.e,x,l)
            if kind=='content':
                np.testing.assert_array_equal(z[:,:,:g.d],mask)
                code=z[:,:,g.d:]
                assert np.isfinite(code).all()
                if mode:
                    old=mask[:,:-1]
                    np.testing.assert_array_equal(code[:,1:][old],code[:,:-1][old])
                    if mode in (1,3):np.testing.assert_allclose(code[mask],v[mask],atol=1.e-6)
                fields.update(executed=code,confirmed=v,mask=mask)
            else:
                fields['variance']=z[:,:,:2]
                assert np.isfinite(z).all()
        write(path,seed=s,method=m,eval_seed=test(i),task=g.e,split=sp,protocol=digest(PLAN),
              reward=r,success=y,length=l,seconds=time.monotonic()-start,
              nparams=count({k:w for k,w in p.items() if k not in ('dv','dm','dbin')}),**fields)
        note(i,s,m,sp,'saved',round(time.monotonic()-start,2))

def run(i,s):
    check(i)
    if all(result(i,s,m,sp).is_file() for m in methods(i) for sp in SPLITS):
        note('already collected, skipping',i,s)
        return
    assert s in SEEDS and jax.default_backend()=='gpu' and len(jax.devices())==1
    modeldir(i,s).mkdir(exist_ok=True,parents=True)
    g=Game(env(i),s)
    scene(g,i)
    src=source(i)
    if i not in BASE:
        from evidence_train import memory_train
        memory_train(i,g)
    direct=Agent('DPT',g.d,g.a,g.e in CONT,g.k*g.h)
    runner=g.make_roll(direct,False)
    for m in DIRECT:
        par=load_model(modeldir(g.e,s)/(m+'.msgpack'))
        run_eval(i,g,m,runner,par)
    width,donor=donors(i,g)
    actor=params(CTRL[src],s,'Adapt')
    models={h:load_model(modeldir(src,s)/('Fit'+h+'.msgpack'),PARTIAL) for h in HEADS}
    for h in HEADS:
        est=Partial(h,g.d,False)
        runner=g.make_roll(Content(g,est,width),False)
        for a in (MODES if i in BASE else ('Write',)):
            run_eval(i,g,a+h,runner,dict(est=models[h],actor=actor,**donor),MODES.index(a),'content')
    if i not in BASE:
        from evidence_train import noise_roll
        noise_roll(i,g,width,actor,models)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1]))
