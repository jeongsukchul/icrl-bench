"""Exploratory contrasts on existing tapes, fixed episode-5 landmark."""
import numpy as np
from audit_transfer import raw, SEEDS, SPLITS, save


def handoff(sp,s):
    with np.load(raw('E18',s,sp)) as z:
        assert list(z['methods'])==['GG','GF','FG','FF']
        r,c,b=z['reward'],z['cost'],z['budgets']
        v=100*(c>b[None,:,None])
    for i,first in [(0,'G'),(2,'F')]:
        for a in (r,c,v):
            np.testing.assert_array_equal(a[i,:,:5],a[i+1,:,:5])
        seen=r[i,:,:5].any(1)
        for mask in (seen,~seen):
            def metrics(j):
                return [r[j,mask,5:].sum(1), c[j,mask,5:].mean(1), v[j,mask,5:].mean(1),
                        100*r[j,mask,5:].any(1)]
            rec=dict(split=sp,seed=s,prefix=first,hit_by_5=mask is seen,task_count=int(mask.sum()))
            for field,gaussian,fm in zip(('R','C','V','hit6_20'),metrics(i),metrics(i+1)):
                rec.update({field+'_G':gaussian.mean(),field+'_F':fm.mean(),field+'_F_minus_G':(fm-gaussian).mean()})
            yield rec


def policy(sp,s,tag):
    with np.load(raw('E10',s,sp,tag)) as z:
        r,valid=z['reward'][0],z['valid'].astype(bool)
        prior=(r.cumsum(-1)-r)>0
        a,b=map(list(z['methods']).index,['resample','exchange'])
        o=list(z['methods']).index('oracle')
        dx,dy=z['latent_error'][[a,b]]
        delta=z['actor_error'][b]-z['actor_error'][a]
        near=(np.minimum(dx,dy)>0)&(np.maximum(dx,dy)<=1.05**2*np.minimum(dx,dy))
        for seen in (False,True):
            mask=valid&(prior[...,None]==seen)
            def avg(x,m):
                n=m.sum((1,2))
                return ((x*m).sum((1,2))[n>0]/n[n>0]).mean()
            yield dict(split=sp,seed=s,student=tag,prior_hit=seen,states=int(mask.sum()),
                       near_states=int((mask&near).sum()),distance_true=avg(z['latent_error'][o],mask),
                       action_true=avg(z['actor_error'][o],mask),action_delta=avg(delta,mask),
                       action_delta_near=avg(delta,mask&near))


if __name__=='__main__':
    save('landmark.csv',[a for sp in SPLITS for s in SEEDS['E18'] for a in handoff(sp,s)])
    save('history.csv',[a for sp in SPLITS for s in SEEDS['E10'] for tag in ('goal','raw') for a in policy(sp,s,tag)])
