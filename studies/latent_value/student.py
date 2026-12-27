"""E10: actor interventions at fixed recurrent state and in closed loop."""
import sys
from functools import partial
from timing import previous
import numpy as np
import jax
import jax.numpy as j
from paths import ROOT, I, ES, SPLITS, raw, sha, save, read
from student_eval import prepare, g, Protocol, K,H,N,net,key,checkpoints,codes,HOLDOUT

MODES=('original','resample','exchange','fixed','stale','oracle')
BLOCKS=(H+7)//8
ROWS=j.arange(N)
half=jax.random.normal(jax.random.PRNGKey(g.cfg['bank_seed']),(8,32))
BANK=j.concatenate((half,-half))

def pairing(budget):
    order=np.argsort(budget,kind='stable')
    donor=np.zeros(len(order),int)
    donor[order]=order[np.arange(len(order))^1]
    assert np.all(donor!=np.arange(len(order))) and np.array_equal(donor[donor],np.arange(len(order)))
    return donor

def codeset(model,h):
    draws=g.samples(model['params'],'gaussian',h,j.broadcast_to(BANK,(len(h),16,32)),g.cfg['nfe'])
    stats=model['stats']
    decoded=g.decode(draws,stats)[0]
    return (decoded-stats['z_mean'])/stats['z_std']

def indices(rng):
    select,reselect,ak=jax.random.split(rng,3)
    idx=jax.random.randint(select,(N,K,BLOCKS),0,16)
    alt=(idx+jax.random.randint(reselect,idx.shape,1,16))%16
    return idx,alt,ak

def build(proto):
    @partial(jax.jit,static_argnames=('trace',))
    def play(actor,model,layout,budget,seeds,rng,mode,donor_z,true_z,trace=False):
        idx,alt,ak=indices(rng)
        eps=jax.random.normal(ak,(N,K,H,2))
        home,state=proto.start(layout,budget,seeds)
        def step(carry,t):
            s,f,e,ac,cache,prev,lag=carry
            frame=proto.frame(s,budget,f)
            obs=proto.evidence_features(e)
            af=g.p.scared_frame(frame,obs,proto.action)
            hidden,ac=net.cached_sequence(actor['params'],actor['spectral'],actor['input_norm'],af,ac,t)
            stats=model['stats']
            h,cache=net.cached_sequence(model['params']['encoder'],model['spectral'],stats['norm'],frame,cache,t)
            cond=j.concatenate((h,obs),axis=-1)
            ep=j.minimum(s.episode,K-1)
            st=j.minimum(s.step,H-1)
            block=st//8
            refresh=(s.episode<K)&(st%8==0)
            first=(ep==0)&(st==0)
            def update():
                all_z=codeset(model,cond)
                here=all_z[ROWS,idx[ROWS,ep,block]]
                other=all_z[ROWS,alt[ROWS,ep,block]]
                choose=jax.lax.switch(mode,(
                    lambda:here,lambda:other,lambda:donor_z[ROWS,ep,block],
                    lambda:j.where(first[:,None],here,prev),
                    lambda:j.where(first[:,None],here,lag),lambda:true_z))
                return j.where(refresh[:,None],choose,prev),j.where(refresh[:,None],here,lag)
            z,newlag=jax.lax.cond(refresh.any(),update,lambda:(prev,lag))
            mu,ls=net.actor_distribution(actor['params'],'actor',j.concatenate((hidden,z),-1),primary=True)
            action=j.tanh(mu+j.exp(ls)*eps[ROWS,ep,st])
            nxt,ev=proto.step(s,home,layout,budget,action)
            hit=ev.valid&(ev.reward>0)
            ok=j.isfinite(z).all()&j.isfinite(action).all()&j.all(~hit|ev.ended)
            basic=(ep,ev.valid,hit,ev.cost,ev.ended,ok)
            record=(basic,(refresh,st,hidden,cond,z)) if trace else basic
            return (nxt,proto.feedback(ev),proto.evidence_update(e,ev),ac,cache,z,newlag),record
        zero=j.zeros((N,32))
        init=(state,proto.initial_feedback(N),proto.evidence_start(N),net.init_cache(N,proto.T+1),
              net.init_cache(N,proto.T+1),zero,zero)
        return jax.lax.scan(step,init,j.arange(proto.T))[1]
    return play

def fixed_history(actor,model,rng,trace,tape,truth,budget):
    idx,alt,_=indices(rng)
    idx,alt=np.asarray(idx),np.asarray(alt)
    assert (idx!=alt).all()
    choose,st,hidden,cond,logged=tape
    t,lane=np.where(np.asarray(choose))
    ep=np.asarray(trace[0])[t,lane]
    block=np.asarray(st)[t,lane]//8
    active=np.zeros((N,K,BLOCKS),bool)
    active[lane,ep,block]=True
    assert active.sum()==len(t) and active[:,:,0].all()
    assert not np.any(np.diff(active.astype(int),axis=-1)>0)
    gather=np.zeros_like(active,dtype=np.int32)
    gather[lane,ep,block]=t
    # When the other task terminates early only its last observed refresh is available.
    gather=np.maximum.accumulate(gather,axis=-1)
    slots=np.arange(N)[:,None,None]
    donor=pairing(budget)
    @jax.jit
    def vector(model,c,draw):
        return codeset(model,c)[j.arange(len(c)),draw]
    def sample(rows,draw):
        data=cond[gather[rows],slots[rows]].reshape(-1,cond.shape[-1])
        return np.asarray(vector(model,data,draw.reshape(-1))).reshape(N,K,BLOCKS,32)
    orig=sample(np.arange(N),idx)
    same=sample(np.arange(N),alt)
    other=sample(donor,alt)
    err=np.max(np.abs(orig[lane,ep,block]-np.asarray(logged[t,lane])))
    assert err<1.e-4,err
    last=previous(orig,active)
    z=np.stack([orig,same,other,np.broadcast_to(orig[:,:1,:1],orig.shape),last,
                np.broadcast_to(np.asarray(truth)[:,None,None],orig.shape)])
    h=hidden[gather,slots].reshape(-1,hidden.shape[-1])
    @jax.jit
    def act(x,lat):
        features=j.concatenate((x,lat),-1)
        mu,_=net.actor_distribution(actor['params'],'actor',features,primary=True)
        return j.tanh(mu)
    acts=np.stack([np.asarray(act(h,code.reshape(-1,32))).reshape(N,K,BLOCKS,2) for code in z])
    valid=active.copy()
    valid[:,0,0]=False
    def distance(x):return np.where(valid[None],np.square(x-x[:1]).mean(-1),0)
    return dict(actor_error=distance(acts),latent_error=distance(z),valid=valid,donor=donor,
                idx=idx,alt=alt,code_error=err),j.asarray(other)

def run(s,tag,smoke=False,split=None):
    assert tag in ('goal','raw') and jax.default_backend()=='gpu' and len(jax.devices())==1
    if not smoke:
        ready=read(I/'synthesis/ready.json')['E04']
        assert ready['verified']==ready['target']==18 and ready['completed']
        assert (ROOT/'checks/E04-gate.json').is_file()
    _,actor,model,digest,_=next(prepare(s,'student_'+tag))
    ctrl,_,cfg,tc,ac=checkpoints(tag,s)
    proto=Protocol('darkpoint',K,H)
    play=build(proto)
    es=HOLDOUT if smoke else ES['E10']
    assert not smoke or split in SPLITS
    for sp in ([split] if split else SPLITS):
        dest=raw('E10',s,sp,tag)
        if not smoke and dest.exists():
            with np.load(dest) as z:assert z['source']==sha(__file__) and z['sha']==digest
            continue
        stream=101+SPLITS.index(sp)
        x,b,q=proto.scenarios(es,stream,N,sp)
        assert np.unique(np.asarray(x)[:,0],axis=0).shape[0]==N
        rng=key(es,stream+100)
        truth=(codes(ctrl,cfg,x,tag)-model['stats']['z_mean'])/model['stats']['z_std']
        args=(actor,model,x,b,q,rng)
        print('original',tag,s,sp,flush=True)
        trace,tape=play(*args,j.int32(0),j.zeros((N,K,BLOCKS,32)),truth,trace=True)
        data=[np.stack(g.summarize(trace))]
        metrics,other=fixed_history(actor,model,rng,trace,tape,truth,np.asarray(b))
        if smoke:
            # Validation only, replay an already completed E04 trajectory. No new assignment.
            with np.load(I/'out'/f'student_{tag}_{s}'/f'sample8_{sp}.npz') as z:
                np.testing.assert_array_equal(z['z'],data[0])
            second=np.stack(g.summarize(play(*args,j.int32(0),other,truth)))
            np.testing.assert_array_equal(second,data[0])
            print('A/A replay passed',s,tag,sp,metrics['code_error'],flush=True)
            return
        for mode in range(1,len(MODES)):
            print('playing',tag,s,sp,MODES[mode],flush=True)
            data.append(np.stack(g.summarize(play(*args,j.int32(mode),other,truth))))
        r,c,l=np.stack(data,1)
        assert (metrics['valid'].sum((1,2))==np.ceil(l[0]/8).sum(-1)-1).all()
        save(dest,reward=r,cost=c,length=l,budgets=b,layouts=x,seeds=q,eval_seed=es,methods=MODES,
             tag=tag,seed=s,split=sp,source=sha(__file__),sha=digest,teacher=tc,adapter=ac,**metrics)
        print('verified',dest,flush=True)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('seed',type=int)
    cli.add_argument('tag',choices=['goal','raw'])
    cli.add_argument('split',choices=SPLITS,nargs='?')
    cli.add_argument('--smoke',action='store_true')
    a=cli.parse_args()
    if a.smoke and not a.split:cli.error('use --smoke with an explicit existing split')
    run(a.seed,a.tag,smoke=a.smoke,split=a.split)
