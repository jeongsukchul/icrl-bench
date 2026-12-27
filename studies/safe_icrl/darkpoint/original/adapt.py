"""Frozen-encoder Teacher PPO-Lag robustness ablation. No true-code bypass at evaluation."""
from dataclasses import replace
from flax.serialization import to_bytes,from_bytes
from icrl_bench.artifacts import atomic,durable_bytes
from rollout import *

ARMS=('exact','gaussian','shuffle','matched')
B=128
CAP=300000
M=len(ARMS)

def collector(p,cfg):
    # Reuse the original shaping and budget from the same physical task.
    def one(ctrl,x,b,q,rng,z):
        home,state=p.start(x,b,q)
        def step(st,t):
            pub=p.public(st,b)
            mu,ls,vr,vc=T.forward(ctrl,pub,z,cfg)
            raw=mu+j.exp(ls)*jax.random.normal(jax.random.fold_in(rng,t),mu.shape)
            nxt,ev=p.step(st,home,x,b,j.tanh(raw))
            before=-j.linalg.norm(p.observe(st.physics,st.step)[:,12:14]-x[:,0],axis=-1)/3.
            after=-j.linalg.norm(p.sensor(ev)*1.5-x[:,0],axis=-1)/3.
            shaped=ev.reward+(cfg.gamma*j.where(ev.ended,0.,after)-before)-.002-.15*(ev.ended&(ev.reward<=0.))
            logp=T.normal_tanh_log_prob(mu,ls,raw)
            batch=T.Rollout(pub,z,raw,logp,mu,ls,vr,vc,j.where(ev.valid,shaped,0.),ev.cost/j.maximum(b,1.),ev.valid,ev.ended)
            return nxt,(batch,ev.reward,ev.cost)
        return jax.lax.scan(step,state,j.arange(H))[1]
    return jax.jit(jax.vmap(one,in_axes=(0,None,None,None,None,0)))

def cases(bank,r,s):
    rng=np.random.default_rng([3661,s,r])
    w=rng.choice(len(bank['truth']),B,replace=False)
    ep=rng.integers(K,size=B)
    k=rng.integers(16,size=B)
    z=bank['truth'][w]
    estimate=bank['z'][w,ep,k]
    residual=estimate-z
    perm=np.roll(np.arange(B),rng.integers(1,B))
    gaussian=rng.standard_normal(z.shape).astype('f')*np.sqrt(np.mean(residual**2,axis=0))
    before=np.stack([z,z+gaussian,z+residual[perm],estimate])
    inp=before.clip(-1.,1.)
    err=inp-z[None]
    stats=dict(rms=np.sqrt(np.mean(err**2,axis=(1,2))),bias=np.linalg.norm(err.mean(1),axis=-1),
        clip_rate=(before!=inp).mean(axis=(1,2)))
    return (bank['layout'][w],bank['budget'][w],bank['seeds'][w],key(s,760,r),inp),stats

def batch_indices(v,seed,r):
    perms=[]
    for arm,x in enumerate(v):
        if not x.any():x=x.copy();x[0,0]=True
        perms.append(list(T.permutations(x,512,6,np.random.default_rng([seed,r,561]))))
    mat=np.array(perms,dtype=np.int32)
    return mat[:,:,0],mat[:,:,1].astype(bool)

def train(s,root,base,settings,proto,tsha,asha):
    bankpath=root/'train_bank.npz'
    with np.load(bankpath) as f:bank=dict(f)
    assert bank['teacher']==tsha and bank['adapter']==asha
    cfg=replace(settings,context_mode='raw',context_size=32)
    original={k:v for k,v in base.items() if k!='encoder'}
    opt=T.make_optimizer(cfg)
    p=jax.tree.map(lambda v:j.stack([v]*M),original)
    state=jax.vmap(opt.init)(p)
    dual=np.tile(np.array(read(SRC/f'goal_s{s}/teacher/progress.json')['multiplier'],'f'),(M,1))
    steps=np.zeros(M,'i'); updates=steps.copy(); used=steps.copy(); r=0
    path=root/'resume.msgpack'
    trace=[]
    if path.exists():
        p,state,dual,steps,updates,used,r=from_bytes((p,state,dual,steps,updates,used,r),path.read_bytes())
        trace=read(root/'trace.json')[:r]
    collect=collector(proto,cfg)
    targets=T.make_targets(cfg);audit=T.make_policy_audit(cfg)
    epoch=T.make_epoch(cfg,opt)
    def learn_one(params,st,batch,lam,idx,mask):
        tg=targets(batch)
        adv=(tg.reward_advantage-lam[None,:]*tg.cost_advantage)/(1.+lam[None,:])
        tg=tg._replace(reward_advantage=adv,cost_advantage=j.zeros_like(adv))
        flat=jax.tree.map(T.flatten,batch);ft=jax.tree.map(T.flatten,tg)
        def loop(carry,order):
            p0,st0,live=carry
            ii,mm=order
            active=mm&live
            p1,st1,loss=epoch(p0,st0,flat,ft,ii,active,j.float32(0.))
            kl,_=audit(p1,batch)
            return (p1,st1,live&(kl<=.02)),(active.sum(),active.any(1).sum(),kl,loss)
        (p1,st1,_),diagnostics=jax.lax.scan(loop,(params,st,batch.valid.any()),(idx,mask))
        return p1,st1,diagnostics
    learn=jax.jit(jax.vmap(learn_one))
    check=jax.jit(jax.vmap(audit))
    note('adaptation',s,r,steps,dual[:,0])
    while (CAP-steps>=H).any():
        data,diag=cases(bank,r,s)
        b=data[1]
        bins=proto.budget_bins(b)
        batch,rw,cost=collect(p,*data)
        if r==0:
            kl,err=map(np.asarray,check(p,batch))
            assert np.max(np.abs(kl))<1.e-5 and np.max(err)<1.e-3,(kl,err)
        lanes=np.arange(B)[None,:]<((CAP-steps)//H)[:,None]
        valid=np.asarray(batch.valid)&lanes[:,None,:]
        assert (np.asarray(batch.ended).sum(1)==1).all()
        score=np.asarray(rw).sum(1);c=np.asarray(cost).sum(1)
        for a in range(M):
            for i in range(3):
                ix=(bins==i)&lanes[a]
                if ix.any():dual[a,i]=np.clip(dual[a,i]+.1*((c[a,ix]-b[ix])/b[ix]).mean(),0,100)
        indices,mask=batch_indices(valid,s,r)
        p,state,diagnostics=learn(p,state,batch._replace(valid=j.asarray(valid)),dual[:,bins],indices,mask)
        ns,nu,kl,loss=map(np.asarray,diagnostics)
        assert np.isfinite(kl).all() and np.isfinite(loss).all()
        increments=valid.sum((1,2))
        steps+=increments.astype('i')
        updates+=nu.sum(1).astype('i');used+=ns.sum(1).astype('i')
        assert (ns.sum(1)<=6*increments).all() and (ns.sum(1)>=increments).all()
        r+=1
        row={'train/round':r}
        for a,arm in enumerate(ARMS):
            row.update({f'{arm}/steps':int(steps[a]),f'{arm}/updates':int(updates[a]),f'{arm}/samples':int(used[a])})
            if not lanes[a].any():continue
            fields=dict(R=score[a,lanes[a]].mean(),C=c[a,lanes[a]].mean(),V_pct=100*(c[a,lanes[a]]>b[lanes[a]]).mean(),
                      kl=kl[a].max(),**{f'lambda{i}':v for i,v in enumerate(dual[a])},**{k:v[a] for k,v in diag.items()})
            row.update({f'{arm}/{k}':float(v) for k,v in fields.items()})
        trace.append(row)
        if r%5==0 or r==1 or (CAP-steps<H).all():
            note('round',r,steps,updates)
            atomic(root/'trace.json',trace)
            durable_bytes(path,to_bytes((p,state,dual,steps,updates,used,r)))
    assert ((CAP-steps>=0)&(CAP-steps<H)).all()
    hashes=[]
    for a,arm in enumerate(ARMS):
        full=dict(jax.tree.map(lambda v:v[a],p),encoder=base['encoder'])
        f=root/f'{arm}.msgpack'
        durable_bytes(f,to_bytes(full))
        hashes.append(sha(f))
    atomic(root/'trained.json',dict(seed=s,rounds=r,steps=steps.tolist(),updates=updates.tolist(),samples=used.tolist(),
       arms=ARMS,hashes=hashes,base=tsha,adapter=asha,bank=sha(bankpath),source=sha(__file__)))

def evaluate(s,root,base,model,cfg,tsha,asha):
    p=Protocol('darkpoint',K,H)
    online=adaptive(p,cfg,1)
    oracle=playback(p,cfg)
    for sp in SPLITS:
        path=root/f'{sp}.npz'
        if path.exists():continue
        x,b,q,eps,ids,_=draws(p,sp)
        truth=codes(base,cfg,x,'goal')
        data=[];names=[];proposals=[]
        for i,arm in enumerate(ARMS):
            f=root/f'{arm}.msgpack'
            assert sha(f)==read(root/'trained.json')['hashes'][i]
            ctrl=restored(f)
            np.testing.assert_array_equal(codes(ctrl,cfg,x,'goal'),truth)
            dest=root/f'{arm}_{sp}.npz'
            if not dest.exists():
                note(s,arm,sp,'online')
                book,_,trace=online(ctrl,model,x,b,q,eps,ids,truth[:1])
                y=aggregate(trace)
                v=aggregate(oracle(ctrl,x,b,q,eps,j.broadcast_to(truth[None,:,None],(1,N,K,32))))
                save(dest,v=np.concatenate((y,v),1),book=book,checkpoint=sha(f))
            with np.load(dest) as info:
                assert info['checkpoint']==sha(f)
                data.append(info['v']);proposals.append(info['book'])
            names.extend([arm+'_estimated',arm+'_oracle'])
        store(path,names,np.concatenate(data,1),x,b,q,proposals=np.stack(proposals),ids=ids,teacher_sha=tsha,adapter_sha=asha)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    s=int(sys.argv[1]);folder=OUT/f'adapt_{s}'
    ctrl,net0,settings,tsha,asha=checkpoints('goal',s)
    if not (folder/'trained.json').exists():train(s,folder,ctrl,settings,Protocol('darkpoint',1,H),tsha,asha)
    evaluate(s,folder,ctrl,net0,settings,tsha,asha)
    note('complete',s)
