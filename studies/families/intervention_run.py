"""Frozen noise contrasts (P0) and replay with controlled label exposure (P1)."""
import hashlib
import sys
import time
import jax
import numpy as np
from parity_run import Matched, train, load_model
from intervention_spec import *

def game(e,s):
    if e==177:
        from official_env import Alchemy
        g=Alchemy(s)
        g.schema=(np.empty((0,83)), np.empty((0,41)))
        return g
    from parity_world import make
    return make(e,s)

def schedule(g,s):
    # Rebuild the reference mini-batches without accessing any trajectories.
    seq=[]
    sig=hashlib.sha256()
    for stage in range(g.k):
        t=20 if g.e==177 else 1
        n=64*t
        rng=np.random.default_rng([s,177,stage])
        ids=rng.permutation(g.ntrain)[:64]
        rng.random((64,t))
        idx=np.r_[rng.permutation(n)+stage*n,rng.integers(n*(stage+1),size=64*4000//g.k-n)]
        rng.shuffle(idx)
        sig.update(ids.tobytes()+idx.tobytes())
        seq.append(idx.reshape(-1,64))
    base=np.concatenate(seq)
    uniform=np.arange(256000)%(n*g.k)
    rng=np.random.default_rng([s,997,g.e])
    rng.shuffle(uniform)
    perm=rng.permutation(len(base))
    shuffled=base[perm]
    np.testing.assert_array_equal(shuffled[np.argsort(perm)],base)
    assert np.bincount(uniform).min()==256000//(n*g.k)
    return sig.hexdigest(),base,shuffled,uniform.reshape(-1,64)

def cache_dir(i,s):
    return modeldir(i,s)/'recovered' if i==200 else modeldir(BASE[i],s)

class Order:
    protocol=PLAN_I
    def __init__(self,i,s,m,g):
        self.i=i
        self.inputs=cache_dir(i,s)
        self.folder=self.inputs if m=='ASTEROID' else modeldir(i,s)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.replay=m in ('Replay','Curriculum','Shuffled')
        self.full=m in ('FixedFull','Replay','Shuffled')
        sig,orig,shuf,unif=schedule(g,s)
        ref=modeldir(BASE[i],s)
        for arm in ('DPT','ASTEROID'):
            assert sig==json.loads((ref/(arm+'.coverage')).read_text())['assignment']
        idx=shuf if m=='Shuffled' else unif if self.full else orig
        self.batches=idx.reshape(g.k,-1,64)
        sources={}
        if self.replay:
            if i==199:
                from replay195 import verify
                verify(s)
            for k in range(g.k):
                src=self.inputs/f'stage{k}.npz'
                sources[src.name]=digest(src)
                with np.load(src) as f:
                    x,q,y,z,t=(f[str(a)] for a in range(5))
                    tasks=np.random.default_rng([s,177,k]).permutation(g.ntrain)[:64]
                    np.testing.assert_array_equal(z,g.target()[tasks])
                    assert len(q)==len(y)==len(t) and (t>=0).all() and (t<x.shape[1]).all()
                    np.testing.assert_array_equal(x[np.arange(len(t))//(len(t)//64),t,:q.shape[1]],q)
        write(self.folder/(m+'.order'),source=sources,original=sig,
              ordered=hashlib.sha256(idx.tobytes()).hexdigest(),
              exposure=hashlib.sha256(np.bincount(idx.ravel()).tobytes()).hexdigest(),
              minibatches=hashlib.sha256(b''.join(sorted(v.tobytes() for v in idx))).hexdigest())
    def check(self):guard(self.i)

def fit(i,s,m,g):
    e=BASE[i]
    ref=modeldir(e,s)
    o=Order(i,s,m,g)
    agent=Matched(g,'DPT' if m!='ASTEROID' else m)
    params=train(g,e,s,m,agent,order=o)
    if m in ('Curriculum','ASTEROID'):
        actual=digest(o.folder/(m+'.msgpack'))
        want=digest(ref/'ASTEROID.msgpack')
        a=json.loads((o.folder/(m+'.coverage')).read_text())
        b=json.loads((ref/'ASTEROID.coverage').read_text())
        assert all(a[u]==b[u] for u in ('labels','noops','parameters','assignment'))
        if m=='ASTEROID':assert a['available']==b['available']
        assert actual==want,(m,s,actual,want)
    return agent,params

def run(i,s,m):
    guard(i)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert s in SEEDS and (m in arms(i) or (i==200 and m=='Recover'))
    e=BASE[i]
    g=game(e,s)
    if m=='Recover':
        fit(i,s,'ASTEROID',g)
        d=cache_dir(i,s)
        write(d/'verified.json',sha=digest(d/'ASTEROID.msgpack'),
              files=[digest(d/f'stage{a}.npz') for a in range(g.k)])
        return
    if i in P1:
        agent,params=fit(i,s,m,g)
    else:
        from intervention_noise import frozen
        agent,params=frozen(i,s,m,g)
    roll=g.make_roll(agent,False)
    es=evaluation_seed(e)
    for sp in splits(e):
        guard(i)
        path=raw(i,s,m,sp)
        if path.exists():continue
        tic=time.monotonic()
        blocks=[]
        for j0 in range(0,g.n,128):
            ix=np.arange(j0,min(g.n,j0+128))
            if i in P0:params["fixed"]=agent.block(es+j0,len(ix))
            blocks.append(roll(params,sp,ix,g.k,0,es+j0))
        vals=[np.concatenate(v) for v in zip(*blocks)]
        r,c,y,l=vals[:4]
        w=g.sets[sp]
        data={a:w[a] for a in ('world','starts','keys','source','pots','stones') if a in w}
        if e==177:data.update(g.extra)
        else:data.update(cost=c,budget=w.get('budget',np.zeros(g.n)))
        if len(vals)>4:data['probe']=vals[4]
        if m=='Curriculum':
            with np.load(raw(e,s,'ASTEROID',sp)) as f:
                for name,v in dict(reward=r,length=l,success=y,**data).items():
                    np.testing.assert_array_equal(f[name],v)
        write(path,seed=s,method=m,eval_seed=es,split=sp,protocol=digest(PLAN_I),
              reward=r,success=y,length=l,seconds=time.monotonic()-tic,**data)
        note('saved',path.name)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100,sys.argv[3])
