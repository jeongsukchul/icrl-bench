"""One causal trajectory per branch from a common prefix and common reset keys."""
from common import *
import sys
import jax
import jax.numpy as j
from icrl_bench.pipelines.crax_posterior import Protocol,key
from icrl_bench.context.estimators.native_direct_z import samples,decode
from icrl_bench.context import native_latent_teacher as T
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import restored,sha

def agents(exp,s):
    if exp=='E24':
        base=ROOT.parent/'transfer_interventions_1217'
        tr=base/'estimator/inputs'/f'goal_s{s}'
        model=base/'out'/f'inference_{s}'
    else:
        base=ROOT/'models'/f'E25-{s}' if exp=='E25' else REPO.parent/'gym-f1/runs/CRAX_MultiTask_Posterior_20261203/halfcheetah'/f'seed_{s}'
        tr=base/'teacher'
        model=base
    fit=json.loads((tr/'fit.json').read_text())
    assert sha(tr/'policy.msgpack')==fit['sha256']
    cfg=T.TaskSettings(**fit['settings'])
    pair=[];hashes=[fit['sha256']]
    for a in ('gaussian','fm'):
        d=(model/a if exp=='E24' else model)/'models'/a
        f=json.loads((d/'fit.json').read_text())
        assert sha(d/'model.msgpack')==f['sha256'] and f['teacher_sha256']==fit['sha256']
        hashes.append(f['sha256']); pair.append(restored(d/'model.msgpack'))
    jax.tree.map(np.testing.assert_array_equal,pair[0]['stats'],pair[1]['stats'])
    stack=lambda a,b:j.stack([a,b])
    pack=(jax.tree.map(stack,*(w['params']['encoder'] for w in pair)),
          jax.tree.map(stack,*(w['spectral'] for w in pair)),
          pair[0]['stats'],[w['params']['head'] for w in pair])
    return restored(tr/'policy.msgpack'),cfg,pack,hashes

def compile_run(p,cfg,n,exp):
    K,H,A=p.K,p.H,p.action
    rows=j.arange(n)
    cached=jax.vmap(net.cached_sequence,in_axes=(0,0,None,None,0,None))
    @jax.jit
    def run(ctrl,models,x,b,q,eps,noise,mode):
        enc,spec,stats,heads=models
        home,state=p.start(x,b,q)
        cache=jax.tree.map(lambda a:j.stack((a,a)),net.init_cache(n,K*H+1))
        zero=j.zeros((n,32))
        oracle=T.encode_context(ctrl,p.context(x),cfg) if exp=='E25' else zero
        init=(state,p.initial_feedback(n),p.evidence_start(n),cache,zero,zero)
        def step(carry,t):
            s,prev,e,cache,z,center=carry
            ep=j.minimum(s.episode,K-1)
            start=(s.episode<K)&(s.step==0)
            public=p.public(s,b)
            h,cache=cached(enc,spec,stats['norm'],p.frame(s,b,prev),cache,t)
            def fresh():
                obs=p.evidence_features(e)
                w=noise[rows,ep,None,:]
                def pred(i,a):
                    cond=j.concatenate((h[i],obs),-1)
                    r=samples(dict(head=heads[i]),('gaussian','fm')[i],cond,a,16)[:,0]
                    return decode(r,stats)[0]
                g,f=pred(0,w),pred(1,w)
                prop=j.where(((ep>=5)&(mode==1))[:,None],f,g)
                if exp=='E25':prop=j.where(mode==4,oracle,prop)
                mean=pred(0,w*0) if exp=='E24' else zero
                return j.where(start[:,None],prop,z),j.where(start[:,None],mean,center)
            z,center=jax.lax.cond(start.any(),fresh,lambda:(z,center))
            mu,ls=T.action_from_code(ctrl,public,z,cfg)
            a_noise=j.exp(ls)*eps[rows,ep,j.minimum(s.step,H-1)]
            if exp=='E24':
                middle=T.action_from_code(ctrl,public,center,cfg)[0]
                mu=j.where(((ep>=5)&(mode==2))[:,None],middle+2*(mu-middle),mu)
                a_noise=j.where(((ep>=5)&(mode==3))[:,None],2*a_noise,a_noise)
            act=j.tanh(mu+a_noise)
            nxt,ev=p.step(s,home,x,b,act)
            trace=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(act).all(-1),
                   j.where((ep==5)&start,e.hi-e.lo,0.),j.where((ep==5)&start,1,0))
            return (nxt,p.feedback(ev),p.evidence_update(e,ev),cache,z,center),trace
        return jax.lax.scan(step,init,j.arange(K*H))[1]
    return run

def main(seed,exp):
    assert jax.default_backend()=='gpu'
    net.configure_paper_model()
    if exp=='E25':
        import car
        car.setup()
        p=car.GoalOnly('safecar',20,75)
    elif exp=='E26':p=Protocol('halfcheetah',10,200)
    else:p=Protocol('darkpoint',20,75)
    n={'E24':256,'E25':128,'E26':96}[exp]
    modes={'E24':[0,1,2,3],'E25':[0,1,4],'E26':[0,1]}[exp]
    ctrl,cfg,models,hashes=agents(exp,seed)
    assert cfg.public_size==p.public_size and cfg.action_size==p.action
    run=compile_run(p,cfg,n,exp)
    es=2026122400+int(exp[1:])
    for ix,sp in enumerate(SPLITS):
        if (ROOT/'raw'/f'{exp}-{seed}-{sp}.npz').exists():continue
        x,b,q=map(j.asarray,p.scenarios(es,ix+11,n,sp))
        noise=jax.random.normal(key(es,20+ix),(n,p.K,32))
        eps=jax.random.normal(key(es,30+ix),(n,p.K,p.H,p.action))
        pack=[];times=[]
        for mode in modes:
            started=time.perf_counter()
            trace=run(ctrl,models,x,b,q,eps,noise,j.asarray(mode))
            ep,valid,r,c,end,ok,gap,nstart=map(np.asarray,trace)
            assert ok.all() and (end.sum(0)==p.K).all() and (nstart.sum(0)==1).all()
            def aggregate(v):
                y=np.zeros((n,p.K),np.float64)
                np.add.at(y,(np.arange(n)[None,:],ep),v*valid)
                return y
            result=np.stack([aggregate(v) for v in (r,c,valid)])
            assert np.isfinite(result).all()
            if mode==0:width=gap.sum(0)
            elif mode!=4:
                np.testing.assert_allclose(width,gap.sum(0),atol=1e-5)
                np.testing.assert_allclose(pack[0][:,:,:5],result[:,:,:5],atol=1e-5)
            pack.append(result);times.append(time.perf_counter()-started)
            note(exp,seed,sp,mode,round(times[-1],1),'seconds')
        r,c,l=np.stack(pack,1)
        gate=(width>.15) if exp=='E26' else (r[0,:,:5].sum(1)==0)
        names=[['GG','GF','Head2','Noise2','Oracle'][k] for k in modes]
        save(exp,seed,sp,names,r,cost=c,length=l,budget=b,gate=gate,width=width,layout=x,keys=q,seconds=times,hashes=hashes)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
