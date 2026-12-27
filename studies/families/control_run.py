"""Train one shared conditional actor per seed. No private label enters ordinary evaluation."""
import json
import sys
import time

import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn, serialization

from control_spec import *
from prefix_world import Game, key
from prefix_model import Agent, append, encode
from prefix_run import load_model


def features(e,q,z):
    # Remove episode number only from the new low-level controller.
    public = q[:,:-1] if e in (80,82,86,87) else j.concatenate([q[:,:-2],q[:,-1:]],-1)
    return j.concatenate([public,z],-1).astype(j.float32)


class Controller(nn.Module):
    e: int
    @nn.compact
    def __call__(self,x):
        for _ in range(2):
            x=nn.relu(nn.Dense(128)(x))
        y=nn.Dense(TASKS[self.e][7])(x)
        return j.tanh(y) if self.e in CONT else y


class Collector:
    paired_collection=True
    def __init__(self,e):
        self.e=e
    def init(self,n):
        return ()
    def act(self,p,st,q,rng,ep,mode):
        y=Controller(self.e).apply(p['actor'],features(self.e,q,p['code']))
        return (y if self.e in CONT else jax.random.categorical(rng,y)),()
    def update(self,*args):
        return ()


class Deploy:
    def __init__(self,g,kind,student=False):
        self.e,self.length,self.student=g.e,g.k*g.h,student
        self.base=Agent(kind,g.d,g.a,g.e in CONT,self.length)
        self.kind=kind

    def init(self,n):
        return (j.zeros((n,self.length,64 if self.student else 32)),j.zeros(n,j.int32),
                j.int32(-1),j.zeros((n,self.base.d)))

    def act(self,p,state,q,rng,ep,mode):
        mem,num,last,saved=state
        visible=j.arange(self.length)[None]<num[:,None]
        noise,actkey=jax.random.split(rng)
        def new(_):
            eps=jax.random.normal(noise,(len(q),1,self.base.d))
            return self.base.est.apply(p['est'],mem[:,:,-32:],visible,noise,1,noise=eps)[:,0]
        z=jax.lax.cond(last==ep,lambda _:saved,
                       lambda _:jax.lax.cond(mode==1,lambda _:p['code'],new,None),None)
        if self.student:
            y=self.base.policy.apply(p['policy'],mem[:,:,:32],visible,q,z[:,None])
        else:
            y=Controller(self.e).apply(p['actor'],features(self.e,q,z))
        return (y if self.e in CONT else jax.random.categorical(actkey,y)),z

    def update(self,p,state,ep,x,valid,success,z):
        mem,num,_,_=state
        token=encode(p['estmem'],x)
        if self.student:
            token=j.concatenate([encode(p['polmem'],x),token],-1)
        mem,num=append((mem,num),token,valid)
        return mem,num,ep,z


def codes(g,sp):
    if sp=='train':
        c=g.target()
    elif g.e==80:
        c=g.sets[sp]['world'].reshape(g.n,18)/1.5
    elif g.e==82:
        from icrl_bench.learners.ppo.xland import Context
        rs=g.rules[sp]
        c=Context(64).apply({'params':g.expert['context']},rs.goal,rs.rules)
    elif g.e in ROOM:
        c=g.sets[sp]['world']*2/(int(g.name[4:])-1)-1
    elif g.e==90:
        c=g.rules[g.sets[sp]['world']]
    else:
        c=g.env[sp].z
    c=np.asarray(c,'f')
    assert c.shape==(g.ntrain if sp=='train' else g.n,g.d) and np.isfinite(c).all()
    return c


def collect(g,runner,ids,z,p,demo):
    seq=[]
    size=64 if g.e in (80,82) else 128
    for offset in range(0,len(ids),size):
        ix=ids[offset:offset+size]
        params={'actor':p,'code':j.asarray(z[ix]),'demonstrate':demo}
        x,q,y,v=runner(params,'train',ix,3,0,g.s*10000+offset)
        assert not v[:,3*g.h:].any() and v.reshape(len(ix),g.k,g.h)[:,:3,0].all()
        if demo:
            a=x[:,:,q.shape[-1]:q.shape[-1]+g.a][v]
            np.testing.assert_allclose(a if g.e in CONT else a.argmax(-1),y[v],atol=1e-5)
        target=np.broadcast_to(z[ix,None],(*v.shape,g.d))[v]
        seq.append((np.asarray(features(g.e,q[v],target)),y[v]))
    return tuple(j.asarray(np.concatenate(b)) for b in zip(*seq))


def make_fit(s,e,net,opt,x,y,i):
    @jax.jit
    def block(state,step,data,extra,use):
        def one(st,t):
            par,mom=st
            k1,k2=jax.random.split(key(s,t+1000))
            a=jax.random.randint(k1,(64,),0,len(data[0]))
            b=jax.random.randint(k2,(32,),0,len(extra[0]))
            def batch(u,v):
                return j.concatenate([u[a[:32]],j.where(use,v[b],u[a[32:]])])
            xx,yy=map(batch,data,extra)
            def loss(w):
                pred=net.apply(w,xx)
                if e in CONT:
                    return j.square(pred-yy).mean()
                return optax.softmax_cross_entropy_with_integer_labels(pred,yy).mean()
            err,grad=jax.value_and_grad(loss)(par)
            delta,mom=opt.update(grad,mom,par)
            return (optax.apply_updates(par,delta),mom),err
        return jax.lax.scan(one,state,j.arange(100)+step)

    def fit(state,lo,hi,extra=None):
        rows=[]
        for step in range(lo,hi,100):
            guard(i)
            state,loss=block(state,step,(x,y),extra if extra else (x,y),extra is not None)
            val=float(loss.mean())
            assert np.isfinite(val)
            rows.append({'train/updates':step+100,'train/loss':val,
                         'train/expert_steps':len(x),'train/student_steps':len(extra[0]) if extra else 0})
        return state,rows
    return fit


def train(i,g):
    folder=modeldir(i,g.s)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'Adapt.json').exists():
        return
    start=time.monotonic()
    e,s=g.e,g.s
    z=codes(g,'train')
    n=g.ntrain if e==85 else min(256 if e==80 else 512,g.ntrain)
    ids=np.random.default_rng([i,s,11]).choice(g.ntrain,n,replace=False)
    agent=Collector(e)
    runner=g.make_roll(agent,True)
    net=Controller(e)
    # Input sizes of public queries, excluding episode number.
    dim={80:26,81:6,83:3,84:3,85:3,86:14,87:14,88:3,90:4}
    if e==82:
        sample=g.xl.env.reset(g.xl.p.replace(ruleset=jax.tree.map(lambda t:t[0],g.rules['train'])),key(s,1))
        dim[e]=sample.observation.size+g.rules['train'].goal.shape[-1]+1
    p=net.init(key(s,903),j.zeros((1,dim[e]+g.d)))
    x,y=collect(g,runner,ids,z,p,True)
    assert x.shape[1]==dim[e]+g.d
    note(i,s,'demo',x.shape,y.shape)
    opt=optax.adam(.001)

    fit=make_fit(s,e,net,opt,x,y,i)
    mid,first=fit((p,opt.init(p)),0,2000)
    (folder/'shared2000.msgpack').write_bytes(serialization.to_bytes(jax.device_get(mid)))
    for name in ('BC','Adapt'):
        extra=collect(g,runner,ids,z,mid[0],False) if name=='Adapt' else None
        (w,_),rows=fit(mid,2000,4000,extra)
        f=folder/(name+'.msgpack')
        f.write_bytes(serialization.to_bytes(jax.device_get(w)))
        write(f.with_suffix('.json'),protocol=digest(SPEC),sha=digest(f),
              parameters=sum(t.size for t in jax.tree.leaves(w)),seed=s,
              tasks=ids.tolist(),elapsed=time.monotonic()-start,rows=first+rows)
        note(i,s,name,rows[-1])


def params(i,s,method):
    f=modeldir(i,s)/(method+'.msgpack')
    info=json.loads(f.with_suffix('.json').read_text())
    assert digest(f)==info['sha'] and info['protocol']==digest(SPEC)
    return jax.tree.map(j.asarray,serialization.msgpack_restore(f.read_bytes()))


class Expert(Collector):
    expert_eval=True


def evaluate(i,g,agent,runner,m,par,*,protocol=SPEC,validate=guard):
    e,s=g.e,g.s
    size=min(g.n,32 if g.k*g.h>=8000 else 64 if g.k*g.h>=3000 else 256)
    for sid,sp in enumerate(SPLITS):
        validate(i)
        target=path(i,s,m,sp)
        if target.exists():
            continue
        start=time.monotonic()
        is_truth=m.startswith('Truth')
        z=codes(g,sp) if is_truth else np.zeros((g.n,g.d),'f')
        batches=[]
        for a in range(0,g.n,size):
            ix=np.arange(a,min(g.n,a+size))
            batches.append(runner({**par,'code':j.asarray(z[ix])},sp,ix,g.k,int(is_truth),
                                  g.es+sid+a*2))
        r,c,y,h=(np.concatenate(v) for v in zip(*batches))
        assert np.isfinite(r).all() and np.isfinite(c).all()
        assert r.shape==(g.n,g.k) and ((h>0)&(h<=g.h)).all()
        fields={k:v for k,v in g.sets[sp].items() if k in ('world','keys','starts','order')}
        if e in (80,81):
            fields.update(cost=c,budget=g.sets[sp].get('budget',np.zeros(g.n)))
        with np.load(raw(e,s,'DPTFull',sp)) as ref:
            for k in fields.keys()-{'cost'}:
                np.testing.assert_array_equal(fields[k],ref[k])
        write(target,seed=s,method=m,split=sp,eval_seed=g.es,protocol=digest(protocol),
              reward=r,success=y,length=h,seconds=time.monotonic()-start,**fields)
        note(i,s,m,sp,'saved',round(time.monotonic()-start,1))


def run(i,s):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    guard(i)
    e=SOURCE[i]
    g=Game(e,s)
    for sp in SPLITS:
        if e==82:
            with np.load(REPO/'runs/xland_z64'/f'{sp}.npz') as f:
                np.testing.assert_array_equal(g.sets[sp]['world'],f['ids'])
        if e==80:
            with np.load(ROOT/'raw'/f'E59-42-DPT-{sp}.npz') as f:
                assert np.all(f['budget']==f['budget'][:,0:1])
    train(i,g)
    jax.clear_caches()
    if 'Expert' in methods(i):
        agent=Expert(e)
        evaluate(i,g,agent,g.make_roll(agent,False),'Expert',{})
    for kind,student in [('FM',True),('FM',False),('Gaussian',False),('Point',False)]:
        agent=Deploy(g,kind,student)
        assert agent.length>=g.h*g.k
        runner=g.make_roll(agent,False)
        frozen=load_model(modeldir(e,s)/('Fit'+kind+'Full.msgpack'))
        if student:
            frozen.update(load_model(modeldir(e,s)/'FM1Full.msgpack'))
            for m in ('FMStudent','TruthStudent'):
                evaluate(i,g,agent,runner,m,frozen)
        else:
            for name in ('BC','Adapt'):
                par={**frozen,'actor':params(i,s,name)}
                evaluate(i,g,agent,runner,name+kind,par)
                if kind=='FM':
                    evaluate(i,g,agent,runner,'Truth'+name,par)
        jax.clear_caches()
    assert all(path(i,s,m,sp).exists() for m in methods(i) for sp in SPLITS)
    note('COMPLETE',i,s)


if __name__=='__main__':
    run(int(sys.argv[2]),int(sys.argv[1]))
