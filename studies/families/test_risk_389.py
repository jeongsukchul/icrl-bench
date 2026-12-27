"""Independent scalar comparisons for E389."""
import bar_risk_389 as e
import itertools,math
import numpy as np
from statistics import NormalDist

def score(v,h):
    return 100*np.mean([float(v[i]<v[j])+.5*float(v[i]==v[j]) for i in range(4) for j in range(4) if h[i] and not h[j]])
def check(mu,sd,a,h,vals):
    if not h.any() or h.all():
        assert all(np.isnan(v) for v in vals.values())
        return
    def prob(i,s):
        z=NormalDist(float(mu[i]),float(s))
        return 1-z.cdf(e.edges[a[i]+1])+z.cdf(e.edges[a[i]])
    v=[prob(i,sd[i]) for i in range(4)]
    base=score(v,h)
    null=np.mean([score([prob(i,p[i]) for i in range(4)],h) for p in itertools.permutations(sd)])
    np.testing.assert_allclose([base,null],[vals['Native'],vals['Perm']],atol=1e-9)
    pairs=[(i,j) for i in range(4) for j in range(4) if h[i] and not h[j] and a[i]==a[j]]
    if pairs:
        def compare(i,j,x,y):
            lo,hi=prob(i,x),prob(j,y)
            return 100*(float(lo<hi)+.5*float(lo==hi))
        orig=np.mean([compare(i,j,sd[i],sd[j]) for i,j in pairs])
        rev=np.mean([compare(i,j,sd[j],sd[i]) for i,j in pairs])
        np.testing.assert_allclose([orig,(orig+rev)/2],[vals['Matched'],vals['SameBin']])
    else:assert np.isnan(vals['Matched']) and np.isnan(vals['SameBin'])
if __name__=='__main__':
    rng=np.random.default_rng(389)
    mu=rng.uniform(-1.05,1.05,(112,4))
    mu[:,1]=mu[:,0]+.009
    sd=rng.uniform(.03,.25,mu.shape)
    h=np.array(list(itertools.product([0,1],repeat=4))*7,bool)
    sd[16:32]=.15
    a=abs(mu[...,None]-e.grid).argmin(-1)
    vals=e.scores(mu,sd,a,h,.15)
    for i,x in enumerate(mu):check(x,sd[i],a[i],h[i],{k:v[i] for k,v in vals.items()})
    x=np.broadcast_to(np.arange(256,dtype=float),(3,6,256)).copy()
    x[:,0,:]=np.nan;x[:,:,0]=np.nan
    t=e.summarize(x,np.tile(np.arange(256),(3,5,1)))
    assert t['lo']==t['hi']==128 and min(t['n'])==255
    t={sp:{k:dict(n=[50]*3,mean=3,blocks=[3]*3,lo=.1,hi=5.) for k in ('Native','GainConstant','GainPerm','GainBin')} for sp in e.SPLITS}
    t['OOD']['Native'].update(mean=54,lo=51,hi=57)
    assert e.decision(t)=='selection supported'
    t['OOD']['GainBin']['n'][0]=49
    assert e.decision(t)=='on hold'
    t['OOD']['GainPerm']['hi']=2.99
    assert e.decision(t)=='below practical threshold'
    print('112 synthetic geometries, all hit patterns, ties, 24 permutations, conditional swaps, missing clusters and verdict boundaries OK')
