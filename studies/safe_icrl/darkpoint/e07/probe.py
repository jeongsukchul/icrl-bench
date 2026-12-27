"""E07/08. Frozen conditional inference, no interaction and no gradient updates."""
from replay import *
from functools import partial

DRAWS=64
BATCH=16

@jax.jit
def encode(encoder,spectral,norm,frames,pos,evidence):
    h=net.sequence(encoder,spectral,norm,frames,attention="xla_block256",rematerialize=False)
    return j.concatenate((h[j.arange(len(h))[:,None],pos],evidence),-1)

def build_scorer(cfg):
    @partial(jax.jit,static_argnames=('method',))
    def evaluate(ctrl,head,stats,h,public,truth,eps,u,orig_eps,orig_u,method):
        n=h.shape[0]
        h=h.reshape(-1,h.shape[-1])
        ref=j.broadcast_to(truth[:,None,:],(n,K,32)).reshape(-1,32)
        public=public.reshape(len(h),-1)
        # Include the original draw for the diagonal reconstruction guard only.
        noise=j.concatenate((orig_eps[:,:,None,:],eps),2).reshape(len(h),1+DRAWS,32)
        metrics={}
        if method.startswith('gmm'):
            m=int(method[-1])
            logw,mu,sd=native.MixtureHead(32,components=m).apply(head,h)
            w=j.exp(logw)
            uniforms=j.concatenate((orig_u[:,:,None],u),2).reshape(len(h),1+DRAWS)
            component=j.minimum((uniforms[...,None]>j.cumsum(w,-1)[:,None,:]).sum(-1),m-1)
            rows=j.arange(len(h))[:,None]
            z=mu[rows,component]+sd[rows,component]*noise
            if m==4:
                target=(ref-stats['z_mean'])/stats['z_std']
                logp=logw-32*native.gaussian_nll(target[:,None,:],mu,sd)
                resp=jax.nn.softmax(logp)
                err=j.square(decode(mu,stats)[0]-ref[:,None,:]).mean(-1)
                entropy=-(logw*w).sum(-1)
                metrics.update(entropy=entropy,effective_components=j.exp(entropy),
                    max_weight=w.max(-1),max_responsibility=resp.max(-1),
                    top_mse=err[j.arange(len(h)),j.argmax(w,-1)],
                    best_mse=err.min(-1),weighted_component_mse=(err*w).sum(-1),
                    selected_mse=err[j.arange(len(h)),component[:,0]],
                    weight=w,responsibility=resp,component_mse=err,
                    component_std=sd.mean(-1),component_mu=mu,component_sd=sd,
                    selected=component[:,0])
        else:
            z=samples(dict(head=head),method,h,noise,16)
        decoded,clipped=decode(z,stats)
        x=decoded[:,1:]
        mu=x.mean(1)
        var=x.var(1,ddof=1).mean(-1)
        avg_error=j.square(mu-ref).mean(-1)
        sample_error=j.square(x-ref[:,None]).mean((1,2))
        energy=j.linalg.norm(x-ref[:,None],axis=-1).mean(-1)-0.5*j.linalg.norm(
            x[:,:DRAWS//2]-x[:,DRAWS//2:],axis=-1).mean(-1)
        # Empirical 5th and 95th percentiles. Coverage is marginal, after clipping.
        lo,hi=j.quantile(x,j.asarray([.05,.95]),axis=1)
        def act(obs,latent):
            return j.tanh(T.action_from_code(ctrl,obs,latent,cfg)[0])
        actions=act(j.broadcast_to(public[:,None,:],(len(h),DRAWS,public.shape[-1])),x)
        base=act(public,ref)
        metrics.update(energy=energy,sample_mse=sample_error,mean_mse=avg_error,
            corrected_mean_mse=avg_error-var/DRAWS,variance=var,clip_rate=clipped[:,1:].mean(-1),
            coverage90=((ref>=lo)&(ref<=hi)).mean(-1),width90=(hi-lo).mean(-1),
            action_mse=j.square(actions-base[:,None]).mean((1,2)))
        values={k:v.reshape((n,K)+v.shape[1:]) for k,v in metrics.items()}
        return decoded[:,0].reshape(n,K,32),values
    return evaluate

def score_one(s,sp,models,ctrl,p,score):
    d=ROOT/'matched'/str(s)
    trace=d/f'trace_{sp}.npz'
    dest=d/f'scores_{sp}.npz'
    orig=OUT/f'inference_{s}'/f'{sp}.npz'
    if dest.exists():
        with np.load(dest) as z:
            assert z['original']==sha(orig) and z['source']==sha(__file__) and z['trace_sha']==sha(trace)
        return
    with np.load(trace) as t, np.load(orig) as a:
        assert t['original']==sha(orig) and t['capture']==sha(ROOT/'capture.py') and t['replay']==sha(ROOT/'replay.py')
        frames=t['frames'];ev=t['evidence'];pos=t['pos']
        truth=a['true_code'];proposals=a['proposals'];orig_eps=a['residual'];orig_u=a['mixture_uniform']
    k1,k2=jax.random.split(key(2026121927,301+SPLITS.index(sp)))
    eps=jax.random.normal(k1,(N,K,DRAWS,32))
    u=jax.random.uniform(k2,(N,K,DRAWS))
    joint={};gmm={};checks=[]
    for i in range(M):
        for j0,(method,model) in enumerate(zip(METHODS,models)):
            blocks=[];guard=[]
            for base in range(0,N,BATCH):
                sl=slice(base,base+BATCH)
                x=frames[i,sl]
                t=pos[i,sl]
                h=encode(model['params']['encoder'],model['spectral'],model['stats']['norm'],x,t,ev[i,sl])
                pub=x[np.arange(len(x))[:,None],t,:p.public_size]
                check,metrics=score(ctrl,model['params']['head'],model['stats'],h,pub,truth[sl],eps[sl],u[sl],
                                     orig_eps[sl],orig_u[sl],method)
                guard.append(check)
                blocks.append(metrics)
            if i==j0:
                error=np.abs(np.concatenate(guard)-proposals[i])
                checks.append([float(np.sqrt((error**2).mean())),float(error.max())])
                note(s,sp,method,'diagonal rms/max',checks[-1])
                if not (checks[-1][0]<=.001 and checks[-1][1]<=.01):
                    raise ValueError("Diagonal model mismatch. No score file published")
            for k in blocks[0]:
                y=np.concatenate([np.asarray(block[k]) for block in blocks])
                assert np.isfinite(y).all()
                if k in ('energy','sample_mse','mean_mse','corrected_mean_mse','variance','clip_rate','coverage90','width90','action_mse'):
                    joint.setdefault(k,np.empty((M,M,N,K),np.float32))[i,j0]=y
                else:
                    assert method=='gmm4'
                    gmm.setdefault(k,np.empty((M,)+y.shape,y.dtype))[i]=y
    np.testing.assert_allclose(joint['sample_mse'],joint['corrected_mean_mse']+joint['variance'],atol=2e-5)
    for v in joint.values():
        np.testing.assert_allclose(v[:,:,:,0],np.broadcast_to(v[:1,:,:,0],(M,M,N)),atol=1e-5)
    save(dest,names=METHODS,original=sha(orig),trace_sha=sha(trace),source=sha(__file__),checks=checks,
         eval_seed=ES,draws=DRAWS,seed=s,split=sp,**joint,**gmm)
    note('published',s,sp)

def run(seeds):
    if not __debug__ or 'A6000' not in jax.devices()[0].device_kind:raise RuntimeError('Check evaluation runtime')
    p=Protocol('darkpoint',K,H)
    score=None
    for s in seeds:
        if (ROOT/'STOP').exists():break
        ctrl,cfg,tc,models=load_models(s)
        if score is None:score=build_scorer(cfg)
        for sp in SPLITS:
            score_one(s,sp,models,ctrl,p,score)
if __name__=='__main__':run(list(map(int,sys.argv[1:])))
