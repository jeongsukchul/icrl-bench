"""Teacher relabels the student's own estimated-code trajectories. No policy gradients."""
import sys
import time
import numpy as np
import jax
import jax.numpy as j
import optax
from flax import serialization
from feedback_spec import *
import control_run as prev
from prefix_world import Game, key
from prefix_run import load_model


class Acting(prev.Deploy):
    record_proposal=True
    collect_episodes=3
    paired_collection=True

    def init(self,n):
        mem,num,last,_=super().init(n)
        return mem,num,last,j.zeros((n,2*self.base.d))

    def act(self,p,state,q,rng,ep,mode):
        # This interface has no true code. A second draw is used for diagnostics only.
        mem,num,last,pair=state
        noise,ak=jax.random.split(rng)
        def new(_):
            def sample(r):
                eps=jax.random.normal(r,(len(q),1,self.base.d))
                mask=j.arange(self.length)[None]<num[:,None]
                return self.base.est.apply(p['est'],mem,mask,r,1,noise=eps)[:,0]
            z=sample(noise)
            other=sample(jax.random.fold_in(noise,991)) if self.kind!='Point' else z
            return j.concatenate((z,other),-1)
        pair=jax.lax.cond(last==ep,lambda _:pair,new,None)
        logits=prev.Controller(self.e).apply(p['actor'],prev.features(self.e,q,pair[:,:self.base.d]))
        return (logits if self.e in CONT else jax.random.categorical(ak,logits)),pair


def collect(i,g,ids,kind,mid,frozen):
    agent=Acting(g,kind)
    runner=g.make_roll(agent,True)
    params={**frozen,'actor':mid,'demonstrate':False}
    assert 'code' not in params and agent.length==g.k*g.h
    truth=prev.codes(g,'train')
    size=64 if g.e in (80,82) else 128
    parts=[]
    for offset in range(0,len(ids),size):
        ix=ids[offset:offset+size]
        seed=g.s*10000+offset
        trace,q,y,v=runner(params,'train',ix,3,0,seed)
        tr=trace.reshape(len(ix),3,g.h,-1)
        assert v.reshape(len(ix),3,g.h)[:,:,0].all()
        pair=tr[:,:,0,:2*g.d]
        assert np.isfinite(pair).all()
        rows,ts=np.nonzero(v)
        ep=ts//g.h
        np.testing.assert_array_equal(trace[v][:,:2*g.d],pair[rows,ep])
        act=trace[v][:,2*g.d:]
        # Recompute a complete batch at the start of each episode with matching random keys.
        for l in range(3):
            logits=prev.Controller(g.e).apply(mid,prev.features(g.e,q[:,l*g.h],pair[:,l,:g.d]))
            actual=tr[:,l,0,2*g.d:]
            if g.e in CONT:
                np.testing.assert_allclose(logits,actual,atol=2e-5)
            else:
                _,ak=jax.random.split(key(seed,l*g.h))
                np.testing.assert_array_equal(actual.argmax(-1),jax.random.categorical(ak,logits))
        parts.append((q[v],y[v],pair,truth[ix],v.reshape(len(ix),3,g.h).sum(2)))
    return tuple(np.concatenate(p) for p in zip(*parts))


def push_collect(i,g,kind,mid):
    import push91 as push
    from push91_eval import proposal_fn
    sample=proposal_fn(g.s,kind)
    envs=[push.setup(t) for t in g.tasks['train']]
    n=len(envs)
    assert n==45
    hist=np.zeros((n,1000,44),'f')
    obs=np.empty((n,1000,36),np.float64)
    labels=np.empty((n,1000,4),'f')
    pairs=[]
    truth=g.target()
    try:
        for ep in range(2):
            o=np.stack([env.reset(seed=g.s+100*r+ep)[0] for r,env in enumerate(envs)])
            xy=np.stack([env._target_pos[:2] for env in envs])
            np.testing.assert_allclose(xy,push.CENTER+push.UNIT*truth,atol=1e-6)
            rng,_=jax.random.split(key(g.s*10000,ep*500))
            mask=np.broadcast_to(np.arange(1000)<ep*500,(n,1000))
            z=np.asarray(sample(hist,mask,rng))
            alt=np.asarray(sample(hist,mask,jax.random.fold_in(rng,991)))
            pairs.append(np.concatenate((z,alt),-1))
            for t in range(500):
                assert not o[:,-3:].any()
                j0=ep*500+t
                row=hist[:,j0]
                obs[:,j0]=o[:,:36]
                row[:,:36]=o[:,:36]
                row[:,36:38]=ep/10,t/500
                u=push.act(mid,o,z)
                labels[:,j0]=push.teacher(o,truth)
                if not t:
                    np.testing.assert_allclose(push.act(mid,obs[:,j0],z),u,atol=1e-6)
                o,r,_=push.rollout(envs,u)
                row[:,38:42]=u
                row[:,42]=t==499
                row[:,43]=r/10
    finally:
        for env in envs:env.close()
    return obs.reshape(-1,36),labels.reshape(-1,4),np.stack(pairs,1),truth,np.full((n,2),500)


def prepare(i,g):
    s,e,parent=g.s,g.e,PARENTS[i]
    folder=modeldir(parent,s)
    shared=folder/'shared2000.msgpack'
    assert digest(shared)==json.loads((out(i)/'expected.json').read_text())['shared'][str(s)]
    opt=optax.adam(.001)
    count_delta=0
    if e==89:
        import push91 as push
        x,y=map(j.asarray,push.archive(s))
        model=push.Actor()
        fit=push.make_fit(s,model,opt,x,y)
        reference=push.actor(s,'BC')
        old=push.actor(s,'Adapt')
        ids=np.arange(45)
    else:
        saved=json.loads((folder/'BC.json').read_text())
        ids=np.asarray(saved['tasks'])
        assert ids.tolist()==json.loads((folder/'Adapt.json').read_text())['tasks']
        model=prev.Controller(e)
        reference=prev.params(parent,s,'BC')
        old=prev.params(parent,s,'Adapt')
        initial=model.init(key(s,903),j.zeros((1,reference['params']['Dense_0']['kernel'].shape[0])))
        x,y=prev.collect(g,g.make_roll(prev.Collector(e),True),ids,prev.codes(g,'train'),initial,True)
        count_delta=len(x)-saved['rows'][-1]['train/expert_steps']
        note('demo count',len(x),'difference',count_delta)
        assert not count_delta or (e==80 and abs(count_delta)<.02*len(x))
        fit=prev.make_fit(s,e,model,opt,x,y,parent)
    state=serialization.from_bytes((reference,opt.init(reference)),shared.read_bytes())
    state=jax.tree.map(j.asarray,state)
    (bc,_),verify=fit(state,2000,4000)
    err=max(float(j.max(j.abs(a-b))) for a,b in zip(jax.tree.leaves(reference),jax.tree.leaves(bc)))
    note('BC replay',i,s,len(x),err)
    first=json.loads((folder/'BC.json').read_text())['rows'][20]['train/loss']
    diff=abs(first-verify[0]['train/loss'])
    note('replay first 100',first,verify[0]['train/loss'],diff)
    assert (diff<1e-4 or (e==80 and count_delta)) and np.isfinite(err),(err,diff)
    if err>=2.e-5 or count_delta:
        assert e!=89
        # Preserve archived baseline and check sensitivity with a fully paired rerun.
        extra=prev.collect(g,g.make_roll(prev.Collector(e),True),ids,prev.codes(g,'train'),state[0],False)
        (refit,_),_=fit(state,2000,4000,extra)
        f=modeldir(i,s)/'ReplayFM.msgpack'
        f.write_bytes(serialization.to_bytes(jax.device_get(refit)))
        write(f.with_suffix('.json'),sha=digest(f),protocol=digest(SPEC),steps=len(extra[0]),
              bc_error=err,first_loss_diff=diff)
        note('replayed original Adapt',len(extra[0]))
    return ids,state,fit,old,dict(shared=digest(shared),bc_error=err,first_loss_diff=diff,expert_steps=len(x),demo_delta=count_delta)


def train_kind(i,g,kind,prepared,frozen):
    ids,mid,fit,old,meta=prepared
    s,e=g.s,g.e
    t0=time.monotonic()
    if e==89:
        import push91 as push
        data=push_collect(i,g,kind,jax.device_get(mid[0]))
        def features(q,z):return push.features(q,z)
        def predict(p,x):return np.clip(np.asarray(push.Actor().apply(p,x)),-1,1)
    else:
        data=collect(i,g,ids,kind,mid[0],frozen)
        def features(q,z):return np.asarray(prev.features(e,q,z))
        def predict(p,x):
            pred=prev.Controller(e).apply(p,x)
            return np.asarray(pred if e in CONT else jax.nn.softmax(pred))
    q,y,pair,truth,counts=data
    assert sum(counts.ravel())==len(y)==len(q) and (counts>0).all()
    assert all(np.isfinite(a).all() for a in data)
    z,alt=np.split(pair,2,-1)
    if kind=='Point':np.testing.assert_array_equal(z,alt)
    elif np.allclose(z,alt):raise ValueError('diagnostic draw duplicated')
    # Episode row offsets recover the exact action-time proposal for every valid transition.
    path0=modeldir(i,s)/(kind+'-proposals.npz')
    write(path0,ids=ids,z=z,alternate=alt,truth=truth,counts=counts)
    ix=(np.cumsum(counts.ravel())-counts.ravel()//2-1).astype(int)
    xx=features(q[ix],z.reshape(-1,g.d))
    yy=features(q[ix],alt.reshape(-1,g.d))
    def probe(p):
        a,b=predict(p,xx),predict(p,yy)
        return dict(energy=float(np.square(a-b).sum(-1).mean()),
                    flip=None if e in CONT else float((a.argmax(-1)!=b.argmax(-1)).mean()))
    base=probe(old)
    elapsed=time.monotonic()-t0
    note(i,s,kind,'student rollout',len(y),'seconds',elapsed)
    for branch in BRANCHES:
        guard(i)
        name=branch+kind
        f=trainfile(i,s,name)
        if f.exists(): continue
        start=time.monotonic()
        c=z if branch=='Est' else np.broadcast_to(truth[:,None],z.shape)
        ztrain=np.repeat(c.reshape(-1,g.d),counts.ravel(),axis=0)
        x=features(q,ztrain)
        (w,_),rows=fit(mid,2000,4000,(j.asarray(x),j.asarray(y)))
        assert np.isfinite(rows[-1]['train/loss'])
        f.with_suffix('.msgpack').write_bytes(serialization.to_bytes(jax.device_get(w)))
        write(f,**meta,protocol=digest(SPEC),sha=digest(f.with_suffix('.msgpack')),seed=s,
              parameters=sum(v.size for v in jax.tree.leaves(w)),method=name,
              proposal_sha=digest(path0),collection_seconds=elapsed,steps=len(y),
              probe=probe(w),base=base,elapsed=time.monotonic()-start,rows=rows)
        note(i,s,name,rows[-1])


def run(i,s,only=None):
    guard(i)
    e=ENV[i]
    assert (e==89 and jax.default_backend()=='cpu') or (e!=89 and jax.default_backend()=='gpu' and len(jax.devices())==1)
    g=Game(e,s)
    modeldir(i,s).mkdir(exist_ok=True,parents=True)
    prepared=None
    for kind in ([only] if only else ('FM','Gaussian','Point')):
        guard(i)
        frozen=load_model(modeldir(e,s)/('Fit'+kind+'Full.msgpack'))
        if not all(trainfile(i,s,b+kind).exists() for b in BRANCHES):
            if prepared is None:
                prepared=prepare(i,g)
            train_kind(i,g,kind,prepared,frozen)
        if e!=89:
            agent=prev.Deploy(g,kind)
            runner=g.make_roll(agent,False)
            replay=modeldir(i,s)/'ReplayFM.msgpack'
            if kind=='FM' and replay.exists():
                refit=serialization.msgpack_restore(replay.read_bytes())
                prev.evaluate(i,g,agent,runner,'ReplayFM',{**frozen,'actor':refit},protocol=SPEC,validate=guard)
        for b in BRANCHES:
            m=b+kind
            f=trainfile(i,s,m)
            record=json.loads(f.read_text())
            assert record['protocol']==digest(SPEC) and record['sha']==digest(f.with_suffix('.msgpack'))
            actor=serialization.msgpack_restore(f.with_suffix('.msgpack').read_bytes())
            if e==89:
                from push91_eval import evaluate
                evaluate(s,m,custom=actor,experiment=i,protocol=SPEC)
            else:
                prev.evaluate(i,g,agent,runner,m,{**frozen,'actor':actor},protocol=SPEC,validate=guard)
        jax.clear_caches()
    note('COMPLETE',i,s,only)


if __name__=='__main__':
    run(int(sys.argv[2]),int(sys.argv[1]),*sys.argv[3:])
