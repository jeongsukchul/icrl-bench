"""DarkPoint priors, event statistics and validation. Pure NumPy."""
import numpy as np
from count_spec import EVAL

DETAIL=('discovery','post','post_success','fallback','goal_fallback','hazard_fallback',
        'split_index','novel_pair','goal_span_x','goal_span_y')

def static(bank,s,sid,eval_seed=EVAL):
    shape=(256,20,64)
    rng=np.random.default_rng([eval_seed+1000,s,sid])
    train=bank[rng.integers(len(bank),size=shape)]
    # Batched rejection from the unbiased placement distribution, with keepouts.
    radii=np.array([.10,.305]+[.18]*8)
    out=np.zeros((np.prod(shape),10,2))
    for i,r in enumerate(radii[1:],1):
        active=np.arange(len(out))
        while len(active):
            x=rng.uniform(r-1.5,1.5-r,(len(active),2))
            ok=np.ones(len(x),bool)
            for k,t in enumerate(radii[:i]):
                ok &= ((x-out[active,k])**2).sum(1)>=(r+t)**2
            out[active[ok],i]=x[ok]
            active=active[~ok]
    return dict(TrainPrior=train,Uniform=(out[:,1:]/1.5).astype('f').reshape(*shape,18))

def summarize(d,verify):
    r,c,b=[d[k].astype(float) for k in ('reward','cost','budget')]
    l=d['length']
    assert r.shape==c.shape==b.shape==(256,20)
    assert np.all((l>0)&(l<=75)&(c>=0)&(c<=5*l)&(b>=10)&(b<=50))
    assert np.isin(r,[0,1]).all() and (b==b[:,:1]).all()
    R,C,V=r.cumsum(1),c.cumsum(1),100.*(c>b)
    k=np.arange(1,21)
    rows=np.stack([r,c,V,R,C,C/k,V.cumsum(1)/k],-1)
    post=R>r
    diag=[R>0,post,post*r]
    if 'draws' in d:
        a,e,z=d['draws'],d['errors'],d['selected']
        ix=verify(a,e,z)
        fail=(e>.5).all(2)
        joint=(a==z[:,:,None]).all(-1).any(2)
        diag.extend([fail.any(-1),fail[...,0],fail[...,1],ix[...,0]!=ix[...,1],~joint,
                     np.ptp(a[...,0],2),np.ptp(a[...,1],2)])
    else:diag+=[np.zeros_like(r)]*(len(DETAIL)-3)
    return rows,np.stack(diag,-1)
