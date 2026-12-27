"""E20. Matched G prefix, two fixed tails and a discovery-dependent spread control."""
import sys, time
import jax
import jax.numpy as j
import numpy as np
from config_next import EVAL, STREAM, BASE, ROOT, output, worlds, sha, save, store
from handoff import agents, Protocol, N, K, H, CUT, key, samples, decode, aggregate, net, T, note

def variance(x):
    return x.var(axis=1,ddof=1).sum(-1)

def compile_play(p,cfg):
    rows=j.arange(N)
    cached=jax.vmap(net.cached_sequence, in_axes=(0,0,None,None,0,None))

    @jax.jit
    def play(ctrl,models,x,b,q,eps,noise,extra,mode):
        enc,spectral,stats,heads=models
        home,state=p.start(x,b,q)
        cache=jax.tree.map(lambda a:j.stack((a,a)),net.init_cache(N,K*H+1))
        # Only information available at or before the end of episode five selects the tail.
        init=(state,p.initial_feedback(N),p.evidence_start(N),cache,j.zeros((N,32)),j.zeros(N,bool))

        def step(carry,t):
            s,prev,e,cache,z,found=carry
            ep=j.minimum(s.episode,K-1)
            start=(s.episode<K)&(s.step==0)
            frame=p.frame(s,b,prev)
            public=p.public(s,b)
            h,cache=cached(enc,spectral,stats['norm'],frame,cache,t)
            use_spread=(mode==2)&(ep>=CUT)&~found
            empty=j.zeros((N,6))
            def refresh():
                obs=p.evidence_features(e)
                cond=[j.concatenate((hidden,obs),-1) for hidden in h]
                def predict(i,w):
                    return samples(dict(head=heads[i]),('gaussian','fm')[i],cond[i],w,16)
                w=noise[rows,ep,None,:]
                raw_g=predict(0,w)[:,0]
                proposals=j.stack((decode(raw_g,stats)[0],decode(predict(1,w)[:,0],stats)[0]),1)
                def rescale():
                    u=extra[rows,ep]
                    g,f=predict(0,u),predict(1,u)
                    m=predict(0,j.zeros_like(w))
                    a=j.clip(j.sqrt((variance(f[:,:16])+1.e-6)/(variance(g[:,:16])+1.e-6)),.25,4.)
                    # The second half is used only for an independent diagnostic.
                    g,f=g[:,16:],f[:,16:]
                    wide=decode(m+(g-m)*a[:,None,None],stats)[0]
                    fm=decode(f,stats)[0]
                    def actvar(c):
                        v=j.broadcast_to(public[:,None,:],(N,16,public.shape[-1]))
                        mu,_=T.action_from_code(ctrl,v.reshape(N*16,-1),c.reshape(N*16,32),cfg)
                        return variance(j.tanh(mu).reshape(N,16,-1))
                    diag=j.stack([a,variance(wide),variance(fm),actvar(wide),actvar(fm),variance(decode(g,stats)[0])],-1)
                    spread=decode(m[:,0]+a[:,None]*(raw_g-m[:,0]),stats)[0]
                    return spread,diag
                wide,diag=jax.lax.cond(j.any(start&use_spread),rescale,lambda:(j.zeros_like(z),empty))
                base=proposals[rows,((mode==1)&(ep>=CUT)).astype(j.int32)]
                return j.where(use_spread[:,None],wide,base),proposals,j.where(use_spread[:,None],diag,empty)
            proposed,candidates,diag=jax.lax.cond(start.any(),refresh,lambda:(z,j.zeros((N,2,32)),empty))
            z=j.where(start[:,None],proposed,z)
            mu,ls=T.action_from_code(ctrl,public,z,cfg)
            act=j.tanh(mu+j.exp(ls)*eps[rows,ep,j.minimum(s.step,H-1)])
            nxt,ev=p.step(s,home,x,b,act)
            found=found|((ep<CUT)&ev.valid&(ev.reward>0))
            trace=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(act).all(-1))
            return (nxt,p.feedback(ev),p.evidence_update(e,ev),cache,z,found),(trace,start,candidates,diag,act,frame,z)
        return jax.lax.scan(step,init,j.arange(K*H))[1]
    return play

def run(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and (N,K,H,CUT)==(256,20,75,5)
    ctrl,cfg,models,tc,ac=agents(seed)
    p=Protocol('darkpoint',K,H)
    play=compile_play(p,cfg)
    def evaluate(es,st,x,b,q,dev=False):
        stream=201 if dev else st+1000
        ak=jax.random.split(key(es,stream),3)[2]
        eps=jax.random.normal(ak,(N,K,H,2))
        noise=jax.random.normal(key(es,504 if dev else st+2000),(N,K,32))
        extra=j.concatenate([jax.random.normal(key(es,st+offset),(N,K,16,32)) for offset in (3000,4000)],axis=2)
        results=[]
        for i,arm in enumerate(['GG'] if dev else ['GG','GF','SpreadG']):
            t=time.monotonic()
            note('start',seed,st,arm)
            trace,start,candidates,diag,act,frame,z=play(ctrl,models,x,b,q,eps,noise,extra,j.int32(i))
            y=aggregate(trace)[:,0]
            ix,lane=np.where(np.asarray(start))
            ep=np.asarray(trace[0])[ix,lane]
            assert len(ix)==N*K and np.unique(lane*K+ep).size==N*K
            def gather(a):
                a=np.asarray(a[ix,lane])
                assert np.isfinite(a).all()
                return a[np.argsort(lane*K+ep)].reshape(N,K,*a.shape[1:])
            book,dg,chosen=map(gather,(candidates,diag,z))
            mask=(np.asarray(trace[0])<CUT)&np.asarray(trace[1])
            prefix=(np.asarray(act)[mask],np.asarray(frame)[mask],np.asarray(trace[2])[mask],np.asarray(trace[3])[mask])
            if not i:
                original=prefix
                first=y
                proposals=book
            else:
                for a,g in zip(prefix,original):np.testing.assert_array_equal(a,g)
                np.testing.assert_array_equal(y[...,:CUT],first[...,:CUT])
                np.testing.assert_array_equal(book[:,:CUT+1],proposals[:,:CUT+1])
            wide=(first[0,:,:CUT].sum(1)==0)[:,None] & (np.arange(K)>=CUT) & (i==2)
            np.testing.assert_array_equal(dg[...,0]>0,wide)
            expected=np.where(((i==1)&(np.arange(K)>=CUT))[None,:,None],book[:,:,1],book[:,:,0])
            np.testing.assert_array_equal(chosen[~wide],expected[~wide])
            if i==2:
                hit=~wide[:,-1]
                np.testing.assert_array_equal(y[:,hit],first[:,hit])
            elapsed=time.monotonic()-t
            results.append((y,book,dg,chosen,elapsed))
            note('finished',seed,st,arm,round(elapsed,1))
        return (*map(np.stack,zip(*results)),np.asarray(eps),np.asarray(noise))

    if seed==42 and not (ROOT/'checks/E20-replay.json').exists():
        path=BASE/'raw/E18-42-ID.npz'
        with np.load(path) as f:
            result=evaluate(int(f['eval_seed']),101,*[j.asarray(f[k]) for k in ('layouts','budgets','seeds')],dev=True)
            y,book,_,_,_,eps,noise=result
            expected=np.stack([f[k][0] for k in ('reward','cost','length')])
            np.testing.assert_array_equal(eps,f['action_noise'])
            np.testing.assert_array_equal(noise,f['residual'])
            np.testing.assert_array_equal(y[0],expected)
            np.testing.assert_allclose(book[0],f["proposals"][0],atol=1e-5,rtol=0)
            store(ROOT/'checks/E20-replay.json',dict(reference=sha(path),source=sha(__file__),matched_tasks=N))
            note('exact E18 replay passed')
    assert (ROOT/'checks/E20-replay.json').is_file()
    es=EVAL['E20']
    for split,streams in STREAM['E20'].items():
        for st in streams:
            dest=output('E20',seed,split,st)
            if dest.exists():
                with np.load(dest) as f:
                    assert f['source']==sha(__file__) and f['teacher']==tc
                continue
            x,b,q=map(j.asarray,worlds('E20',st))
            for a,w in zip((x,b,q),p.scenarios(es,st,N,split)):np.testing.assert_array_equal(a,w)
            y,book,dg,chosen,times,eps,noise=evaluate(es,st,x,b,q)
            save(dest,seed=seed,split=split,layouts=x,budgets=b,seeds=q,eval_seed=es,stream=st,
                reward=y[:,0],cost=y[:,1],length=y[:,2],proposals=book,diagnostics=dg[2],
                chosen=chosen,times=times,noise=noise,action_noise=eps,teacher=tc,
                adapters=ac,source=sha(__file__),prefix_checked=True,methods=['GG','GF','SpreadG'])
            note('saved',dest)

if __name__=='__main__':
    run(int(sys.argv[1]))
