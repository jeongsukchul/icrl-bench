"""E125. Reuse both E124 public sources, never select actions using predictions."""
from vae_fit import *
import context_spec as prev
from context_probe import setup,collect,Agent
from reward_probe import measure
from functools import lru_cache

def dataset(e,s):
    data={}
    if e==81:
        g=Game(e,s)
        setup(g)
        runner=g.make_roll(Agent('DPT',g.d,g.a,True,g.k*g.h),True)
    for sp,src in itertools.product(SPLITS,SOURCES):
        if e==81:
            seq,info=collect(g,runner,src,sp)
        else:
            with np.load(out(124)/f'{s}_{sp}_{src}.npz') as cache:
                assert cache['protocol']==digest(prev.PLAN) and cache['es']==ES and cache['seed']==s
                seq=cache['seq']
                info={k:cache[k] for k in cache.files if k not in ('seq','ref','protocol','es','seed')}
        with np.load(raw(124,s,name(e,'Full','Gaussian'),sp)) as ref:
            for k,val in info.items():np.testing.assert_array_equal(ref[src+'_'+k],val)
        w=info['worlds']
        c=np.c_[np.eye(3)[w[:,0].astype(int)],w[:,1]] if e==81 else w.reshape(len(w),18)/1.5
        info['context']=c.astype('f')
        count=np.cumsum(seq[:,:,-1]==1,axis=1)
        ix=np.arange(len(seq))
        for phase in (0,1,2):
            length=info['lengths'][:,phase]
            seen=np.where(length>0,count[ix,np.maximum(length-1,0)],0)
            assert np.all(seen==0) if phase==0 else np.all(seen>0)

        x=np.zeros((max(32,len(seq)+31),1500,seq.shape[-1]),'f')
        x[:len(seq),:seq.shape[1]]=seq
        data[sp,src]=x,info
        note('matched',sp,src,len(seq))
    return data

def transforms(e,s,v):
    if v=='Raw':return lambda c:c,lambda z:z
    with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
        assert f['protocol']==digest(PLAN)
        center,scale=j.asarray(f['center']),j.asarray(f['scale'])
        if v=='PCA':axes,origin=j.asarray(f['axes']),j.asarray(f['origin'])
    if v in CODECS:
        model=Codec(width(e,'Raw'),width(e,v))
        p=load_model(file(e,s,v,'Codec'),PLAN)
    @jax.jit
    def reconstruct(c):
        if v in CODECS:
            mu=model.apply(p,c,method=model.posterior)[0]
            return model.apply(p,mu,method=model.decode)
        if v=='PCA':return (c-origin)@axes.T@axes+origin
        return c
    @jax.jit
    def decode(z):
        u=z*scale+center
        if v in CODECS:return model.apply(p,u,method=model.decode)
        if v=='PCA':return u@axes+origin
        return u
    return reconstruct,decode

@lru_cache(None)
def make_score(d,h):
    net=estimator(d,h)
    @jax.jit
    def score(p,x,length,rng):
        valid=j.arange(x.shape[1])[None]<length[:,None]
        x=j.where(valid[:,:,None],x,0)
        masked=x.at[:,:,-1].set(j.where(x[:,:,-1]==1,0,x[:,:,-1]))
        noise=jax.random.normal(rng,(len(x),32,d))
        def draw(seq):
            return net.apply(p['est'],encode(p['estmem'],seq),valid,rng,32,noise=noise)
        return jax.lax.map(draw,j.stack((x,masked))).transpose(1,0,2,3)
    return score

COLUMNS=['mae','masked','mask_delta','crps','masked_crps','sd','mu_mae','aux','masked_aux','full_mae']
def aux(e,x,y):
    if e==81:return (x[...,:3].argmax(-1)==y[...,:3].argmax(-1)).astype(float)
    return np.abs(x[...,2:]-y[...,2:]).mean(-1)

def stats(e,x,y):
    goal=slice(3,4) if e==81 else slice(0,2)
    u=measure(x[...,goal],y[:,goal])
    a=aux(e,x,y[:,None,None]).mean(2)
    return np.stack([u[:,0,0],u[:,1,0],u[:,1,0]-u[:,0,0],u[:,0,1],u[:,1,1],u[:,0,2],u[:,0,3],
                     a[:,0],a[:,1],np.abs(x[:,0]-y[:,None]).mean((1,2))],1)

def run_probe(e,s):
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    data=dataset(e,s)
    for v in CASES:
        recon,decode=transforms(e,s,v)
        for h in HEADS:
            m=name(e,v,h)
            score=make_score(width(e,v),h)
            for sid,sp in enumerate(SPLITS):
                guard()
                dest=raw(E,s,m,sp)
                if dest.exists():continue
                fields={}
                for si,src in enumerate(SOURCES):
                    tag=src+'_'
                    x,info=data[sp,src]
                    fields.update({tag+k:a for k,a in info.items()})
                    c=info['context']
                    ix=info['index']
                    n=len(ix)
                    truth=np.asarray(recon(j.asarray(c)))
                    assert np.isfinite(truth).all()
                    if 'reconstructed' in fields:
                        np.testing.assert_array_equal(c,fields[SOURCES[0]+'_context'])
                        np.testing.assert_array_equal(truth,fields['reconstructed'])
                    fields['reconstructed']=truth
                    for step in (1500,2000):
                        model=load_model(file(e,s,v,h,step),OLD if v=='Raw' else PLAN)
                        for phase in ((0,1,2) if step==2000 else (1,)):
                            length=np.pad(info['lengths'][:,phase].astype('i'),(0,31 if n else 32))
                            draws=[]
                            for i in range(0,max(1,n),32):
                                z=score(model,x[i:i+32],length[i:i+32],key(ES+sid,i+si*5000))
                                draws.append(np.asarray(decode(z)))
                            samples=np.concatenate(draws)[:n]
                            assert np.isfinite(samples).all()
                            if phase==0:np.testing.assert_array_equal(samples[:,0],samples[:,1])
                            values=stats(e,samples,c[ix])
                            assert np.isfinite(values).all()
                            if phase==1:fields[tag+f'step{step}']=values
                            if step==2000:
                                fields[tag+f'stats{phase}']=values
                                fields[tag+f'draws{phase}']=samples
                                if v=='Raw':
                                    with np.load(raw(124,s,name(e,'Full',h),sp)) as old:
                                        np.testing.assert_allclose(values[:,:7],old[tag+f'stats{phase}'][:,:7],atol=2e-5)
                write(dest,task=e,method=m,seed=s,split=sp,eval_seed=ES,protocol=digest(PLAN),
                      columns=np.array(COLUMNS),**fields)
                note('saved',dest.name)
if __name__=='__main__':run_probe(int(sys.argv[2]),int(sys.argv[1])%100)
