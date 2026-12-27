"""E22. Four real rollouts with matched public prefix and separate tuning / audit draws."""
import sys
import time
from settings import (ROOT, OLD, METHODS, EVAL, STREAM, sha, read, store, save, integrity,
                      np, worlds, output)
from handoff import agents, Protocol, N, K, H, CUT, key, samples, decode, aggregate, net, T, note
import jax
import jax.numpy as j
from matching import calibrate, FIELDS


def compile_play(p,cfg):
    rows=j.arange(N)
    cached=jax.vmap(net.cached_sequence, in_axes=(0,0,None,None,0,None))

    @jax.jit
    def play(ctrl,models,x,b,q,eps,noise,keys,mode):
        enc,spectral,stats,heads=models
        home,state=p.start(x,b,q)
        cache=jax.tree.map(lambda a:j.stack((a,a)),net.init_cache(N,K*H+1))
        zero=j.zeros((N,32))
        init=(state,p.initial_feedback(N),p.evidence_start(N),cache,zero,
              j.zeros(N,bool),zero,j.ones(N))

        def step(carry,t):
            s,prev,e,cache,z,found,center,scale=carry
            ep=j.minimum(s.episode,K-1)
            start=(s.episode<K)&(s.step==0)
            frame=p.frame(s,b,prev)
            public=p.public(s,b)
            h,cache=cached(enc,spectral,stats['norm'],frame,cache,t)
            switch=(ep>=CUT)&~found
            fit=start&switch&(mode>=2)
            empty=j.zeros((N,len(FIELDS)))

            def refresh():
                obs=p.evidence_features(e)
                cond=[j.concatenate((hidden,obs),-1) for hidden in h]
                def predict(i,w):
                    return samples(dict(head=heads[i]),('gaussian','fm')[i],cond[i],w,16)[:,0]
                w=noise[rows,ep,None,:]
                raw_g=predict(0,w)
                pair=j.stack((decode(raw_g,stats)[0],decode(predict(1,w),stats)[0]),1)
                def rescale():
                    mean=predict(0,j.zeros_like(w))
                    dg=calibrate(ctrl,cfg,stats,heads,cond,public,keys[rows,ep],mode==3,fit)
                    new_scale=j.where(fit,dg[:,0],1.)
                    wide=decode(mean+new_scale[:,None]*(raw_g-mean),stats)[0]
                    return wide,dg,decode(mean,stats)[0],new_scale
                wide,dg,cen,new_scale=jax.lax.cond(fit.any(),rescale,
                    lambda:(zero,empty,zero,j.ones(N)))
                base=pair[rows,((mode==1)&switch).astype(j.int32)]
                code=j.where((fit&(mode==2))[:,None],wide,base)
                return code,pair,dg,cen,new_scale
            proposed,candidates,diag,m,a=jax.lax.cond(start.any(),refresh,
                  lambda:(z,j.zeros((N,2,32)),empty,center,scale))
            z=j.where(start[:,None],proposed,z)
            center=j.where(start[:,None],m,center)
            scale=j.where(start,a,scale)
            mu,ls=T.action_from_code(ctrl,public,z,cfg)
            eps_t=eps[rows,ep,j.minimum(s.step,H-1)]
            base_act=j.tanh(mu+j.exp(ls)*eps_t)
            def head_act():
                middle=T.action_from_code(ctrl,public,center,cfg)[0]
                adjusted=middle+scale[:,None]*(mu-middle)
                return j.where((switch&(scale!=1.))[:,None],j.tanh(adjusted+j.exp(ls)*eps_t),base_act)
            act=jax.lax.cond(mode==3,head_act,lambda:base_act)
            nxt,ev=p.step(s,home,x,b,act)
            found=found|((ep<CUT)&ev.valid&(ev.reward>0))
            trace=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(act).all(-1))
            return (nxt,p.feedback(ev),p.evidence_update(e,ev),cache,z,found,center,scale),(
                    trace,start,candidates,diag,act,frame,z)
        return jax.lax.scan(step,init,j.arange(K*H))[1]
    return play


def run(seed,part):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and (N,K,H,CUT)==(256,20,75,5)
    integrity()
    manifest=sha(ROOT/'checks/inputs.json')
    ctrl,cfg,models,tc,ac=agents(seed)
    p=Protocol('darkpoint',K,H)
    play=compile_play(p,cfg)
    dev=part=='dev'
    src=OLD/'raw/E20-42-ID-201.npz'
    if dev:
        assert seed==42 and sha(src)==read(OLD/'reports/E20/verified.json')['files'][src.name]
    else:
        receipt=read(ROOT/'checks/replay.json')
        assert receipt['inputs']==manifest and receipt['reference']==sha(src)
    streams=[('dev',201)] if dev else [(sp,i) for sp,ss in STREAM.items() for i in ss
                                      if part in ('main',str(i))]
    assert streams
    for sp,st in streams:
        dest=output(seed,sp,st)
        if dest.exists():
            with np.load(dest) as f:
                assert f['manifest']==manifest and f['teacher']==tc
            continue
        if dev:
            with np.load(src) as old:
                es=int(old['eval_seed'])
                x,b,q=[j.asarray(old[k]) for k in ('layouts','budgets','seeds')]
        else:
            es=EVAL
            x,b,q=map(j.asarray,worlds(st))
            for a,w in zip((x,b,q),p.scenarios(es,st,N,sp)):np.testing.assert_array_equal(a,w)
        ak=jax.random.split(key(es,st+1000),3)[2]
        eps=jax.random.normal(ak,(N,K,H,2))
        noise=jax.random.normal(key(es,st+2000),(N,K,32))
        keys=j.stack([jax.random.split(key(es,st+off),N*K).reshape(N,K,2) for off in (3000,4000)],2)
        results=[]
        for i,arm in enumerate(METHODS):
            if dev and i==1: continue
            t=time.monotonic()
            note('start',seed,st,arm)
            trace,start,candidates,diag,act,frame,z=play(ctrl,models,x,b,q,eps,noise,keys,j.int32(i))
            y=aggregate(trace)[:,0]
            ix,lane=np.where(np.asarray(start))
            episode,valid=np.asarray(trace[0]),np.asarray(trace[1])
            ep=episode[ix,lane]
            assert len(ix)==N*K and np.unique(lane*K+ep).size==N*K
            def gather(a):
                a=np.asarray(a[ix,lane])
                assert np.isfinite(a).all()
                return a[np.argsort(lane*K+ep)].reshape(N,K,*a.shape[1:])
            book,dg,chosen=map(gather,(candidates,diag,z))
            mask=(episode<CUT)&valid
            executed=np.asarray(act)
            prefix=(executed[mask],np.asarray(frame)[mask],np.asarray(trace[2])[mask],np.asarray(trace[3])[mask])
            if i==0:
                original=prefix
                first=y
                proposals=book
                miss=first[0,:,:CUT].sum(1)==0
                changed=miss[:,None] & (np.arange(K)>=CUT)
                if dev:
                    with np.load(src) as old:
                        np.testing.assert_array_equal(eps,old['action_noise'])
                        np.testing.assert_array_equal(noise,old['noise'])
                        target=np.stack([old[k][0] for k in ('reward','cost','length')])
                        note('replay mismatch by episode',(y!=target).sum((0,1)))
                        note('initial code errors',np.max(abs(book-old['proposals'][0]),axis=(0,2,3)))
                        np.testing.assert_array_equal(y,np.stack([old[k][0] for k in ('reward','cost','length')]))
                        np.testing.assert_allclose(book,old['proposals'][0],atol=1e-5,rtol=0)
                    note('reproduced 256 E20 ID tasks')
            else:
                for a,g in zip(prefix,original): np.testing.assert_array_equal(a,g)
                np.testing.assert_array_equal(y[...,:CUT],first[...,:CUT])
                np.testing.assert_array_equal(book[:,:CUT+1],proposals[:,:CUT+1])
                np.testing.assert_array_equal(y[:,~miss],first[:,~miss])
            np.testing.assert_array_equal(dg[...,0]>0,changed&(i>=2))
            expected=np.where((changed&(i==1))[...,None],book[:,:,1],book[:,:,0])
            stable=~(changed&(i==2))
            np.testing.assert_array_equal(chosen[stable],expected[stable])
            # Keep the actually applied action sequence in task order, episode boundaries via length.
            np.testing.assert_array_equal(valid,np.arange(K*H)[:,None]<y[2].sum(1))
            elapsed=time.monotonic()-t
            results.append((y,book,dg,chosen,elapsed,executed.transpose(1,0,2)))
            note('finished',seed,st,arm,round(elapsed,1))
            if dev and i>=2:
                d=dg[changed].astype(float)
                v=d[:,4:6].sum(1)/d[:,6:8].sum(1)
                note('dev variance',arm,np.quantile(v,[.25,.5,.75]),'scale',np.quantile(d[:,0],[.01,.5,.99]))
        if dev:
            store(ROOT/'checks/replay.json',dict(reference=sha(src),inputs=manifest,count=N))
            return
        y,book,dg,chosen,times,actions=map(np.stack,zip(*results))
        save(dest,seed=seed,split=sp,layouts=x,budgets=b,seeds=q,eval_seed=es,stream=st,
             reward=y[:,0],cost=y[:,1],length=y[:,2],proposals=book,diagnostics=dg[2:],
             fields=FIELDS,chosen=chosen,times=times,noise=noise,action_noise=eps,teacher=tc,actions=actions,
             adapters=ac,source=sha(__file__),manifest=manifest,prefix_checked=True,methods=METHODS)
        note('saved',dest)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2] or 'main')
