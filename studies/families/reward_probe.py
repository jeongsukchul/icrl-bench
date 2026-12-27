"""Frozen public history replay. Probe values never take part in acting."""
from reward_fit import *
from prefix_run import compact

def reset_sets(g):
    es=ES[0]
    rng=np.random.default_rng(es)
    if g.e==90:
        seq=np.stack([np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]),rng.integers(3)] for _ in range(32)])
        grouped=np.stack([np.concatenate([row[row==x] for x in rng.permutation(3)]) for row in seq])
    for sid,sp in enumerate(SPLITS):
        if g.e==81:g.sets[sp]=route(es,sp)
        elif g.e==80:
            w,b,k=map(np.asarray,g.dp.scenarios(es,11+sid,g.n,sp))
            g.sets[sp]=dict(world=w,budget=b,keys=k)
        elif g.e==84:
            g.sets[sp]['starts']=np.random.default_rng([es,sid]).integers(10,size=(20,40,2),dtype=np.int32)*sid
        else:g.sets[sp]=dict(world=np.tile(np.arange(48),32),order=np.repeat((seq,grouped)[sid],48,axis=0))
        if g.e!=90:
            train=set(map(bytes,np.asarray(g.sets['train']['world'],np.float32)))
            assert not train.intersection(map(bytes,np.asarray(g.sets[sp]['world'],np.float32)))

def target(g,sp):
    w=g.sets[sp]['world']
    if g.e==80:return w[:,0,:]/1.5
    if g.e==81:return w[:,1:2]
    if g.e==84:return 2*w/9.-1.
    return np.asarray(g.rules)[w]

def collect(g,runner,source,sp):
    p=load_model(modeldir(g.e,g.s)/(source+'.msgpack'))
    sid=SPLITS.index(sp)
    size=min(g.n,64 if g.e==84 else 256)
    parts=[]
    for start in range(0,g.n,size):
        ix=np.arange(start,min(g.n,start+size))
        # Train-shaped trace exposes the complete token. limit=K disables teacher actions.
        assert g.k>1
        parts.append(runner(p,sp,ix,g.k,0,ES[0]+sid+start*2))
    data=tuple(np.concatenate(a) for a in zip(*parts))
    x,q,_,valid=data
    reward=np.where(valid,x[:,:,-1],0).reshape(g.n,g.k,g.h)
    ok=np.isclose(reward,1.)
    ep=ok.any(-1)
    if g.e==81:
        with np.load(raw(122,g.s,source,sp)) as base:
            np.testing.assert_equal(ep,base['success'][:g.n])
            np.testing.assert_equal(valid.reshape(g.n,g.k,g.h).sum(-1),base['length'][:g.n])
    goal=target(g,sp).astype('f')
    idx=np.where(ep.any(1))[0]
    t=ep.argmax(1)[idx]
    total=valid.reshape(g.n,g.k,g.h).sum(-1).cumsum(-1)
    seq=compact(data,goal,g.h)[0]
    first=np.isclose(seq[idx,:,-1],1.).argmax(1)
    right=total[idx,t]
    late=total[idx,np.minimum(t+5,g.k-1)]
    assert np.all(first<right) and np.all(seq[idx,first,-1]==1.)
    # Rows are compacted over valid steps; only the causal prefix is visible.
    return seq[idx],dict(goal=goal[idx],index=idx,first_episode=t,
        lengths=np.stack([first,right,late],1),valid_late=(t+5<g.k),
        reward=reward.sum(2),length=valid.reshape(g.n,g.k,g.h).sum(-1),
        worlds=g.sets[sp]['world'],prefix_hash=hashlib.sha256(seq.tobytes()).hexdigest())

def score_fn(e,m,d):
    est=net(e,m)
    @jax.jit
    def score(p,x,length,key):
        valid=j.arange(x.shape[1])[None]<length[:,None]
        x=j.where(valid[:,:,None],x,0)
        r=x[:,:,-1]
        masked=x.at[:,:,-1].set(j.where(j.isclose(r,1.),0,r))
        moved=j.take_along_axis(r,(j.arange(x.shape[1])[None]-1)%j.maximum(length[:,None],1),1)
        shifted=x.at[:,:,-1].set(j.where(valid,moved,0))
        noise=jax.random.normal(key,(len(x),32,d))
        def predict(history):
            mem=encode(p['estmem'],history)
            z=est.apply(p['est'],mem,valid,key,32,noise=noise)
            if e==80:return z[:,:,:2]
            if e==81:return z[:,:,3:4]
            return z
        return jax.lax.map(predict,j.stack((x,masked,shifted))).transpose(1,0,2,3)
    return score

def measure(y,truth):
    err=np.abs(y-truth[:,None,None,:]).mean((2,3))
    # Empirical marginal CRPS using sorted draws and the V-statistic.
    n=y.shape[2]
    penalty=(np.sort(y,axis=2)*(2*np.arange(n)+1-n)[None,None,:,None]).sum(2).mean(-1)/n**2
    return np.stack([err,err-penalty,y.std(2).mean(-1),np.abs(y.mean(2)-truth[:,None,:]).mean(-1)],-1)

def run(e,s):
    guard(123)
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    g=Game(e,s)
    reset_sets(g)
    runner=g.make_roll(Agent('DPT',g.d,g.a,e in (80,81),g.k*g.h),True)
    heads={m:score_fn(e,m,g.d) for m in HEADS}
    for sid,sp in enumerate(SPLITS):
        files={m:raw(123,s,TASK[e]+m,sp) for m in HEADS}
        if all(f.exists() for f in files.values()):continue
        data={}
        for source in SOURCES:
            seq,info=collect(g,runner,source,sp)
            note('prefix',e,s,source,sp,len(seq))
            # Fixed length and batch shapes across all checkpoints.
            xx=np.zeros((max(32,len(seq)+31),g.k*g.h,seq.shape[-1]),'f')
            xx[:len(seq),:seq.shape[1]]=seq
            data[source]=(xx,info)
        for m in HEADS:
            if files[m].exists():continue
            guard(123)
            fields={}
            for source,(xx,info) in data.items():
                fields.update({source+'_'+k:v for k,v in info.items()})
                for step in ([2000] if m=='OldGaussian' else [500,1000,1500,2000]):
                    p=model(e,s,m) if step==2000 else load_model(modeldir(123,s)/(TASK[e]+m+str(step)+'.msgpack'),PLAN)
                    for phase in ([0,1,2] if step==2000 else [1]):
                        ts=np.pad(info['lengths'][:,phase].astype('i'),(0,31))
                        samples=[]
                        for start in range(0,len(info['goal']),32):
                            key_=key(ES[0]+sid,start+SOURCES.index(source)*5000)
                            samples.append(np.asarray(heads[m](p,xx[start:start+32],ts[start:start+32],key_)))
                        y=np.concatenate(samples)[:len(info['goal'])] if samples else np.empty((0,3,32,info['goal'].shape[-1]))
                        assert np.isfinite(y).all()
                        if phase==0:np.testing.assert_allclose(y[:,0],y[:,1],atol=1e-6)
                        fields[f'{source}_{step}_{phase}']=measure(y,info['goal'])
                        if step==2000:fields[f'{source}_samples_{phase}']=y
            write(files[m],seed=s,eval_seed=ES[0],task=e,method=m,split=sp,protocol=digest(PLAN),**fields)
            note('saved',files[m].name)
if __name__=='__main__':run(int(sys.argv[2]),int(sys.argv[1])%100)
