"""Exploratory E15 diagnostic. Analyze already recorded actions without selecting on future outcomes."""
import numpy as np
from score import load, csvfile, ROOT, SEEDS

def diagnostic():
    tab=np.load(ROOT.parent/'alchemy_p9_1216/control.npz')
    results=[]
    for sp in ['ID','OOD']:
        for seed in SEEDS:
            z=load('E15',seed,sp)
            axis=np.repeat(z['order'][:,5],48)
            support=tab['mask'][z['index'][0,:,5]].astype(bool)
            prior=support/support.sum(-1,keepdims=True)
            # Prior and current axis are observable. Each action is the proposed first action.
            # No realized outcome of either action enters this prediction.
            def expected(a):
                outcome=tab['t'][:,axis,a].T
                prob=np.stack([np.sum(prior*(outcome==i),axis=-1) for i in range(8)],-1)
                entropy=-(prob*np.log2(np.maximum(prob,1e-30))).sum(-1)
                utility=(tab['r'][:,axis,a].T*prior).sum(-1)
                return entropy,utility
            h,r=np.diff(np.stack([expected(a) for a in z['action'][:,:,5]]),axis=0)[0]
            d=z['r'][1]-z['r'][0]
            # Counterfactual grouping diagnostic, not a decision policy or confirmatory test.
            for name,m in [('more',h>1e-7),('less',h< -1e-7),('equal',abs(h)<=1e-7)]:
                results.append(dict(split=sp,seed=seed,group=name,n=int(m.sum()),frac=m.mean(),
                                  gain_bits=h[m].mean(),expected_r6=r[m].mean(),observed_r6=d[m,5].mean(),
                                  later=d[m,6:].sum(1).mean(),later_contribution=d[m,6:].sum()/len(m)))
            # Same public history, order and policy noise imply the same proposal for every compatible rule.
            for rep in range(32):
                sl=slice(rep*48,(rep+1)*48)
                ids=z['index'][0,sl,5]
                for value in np.unique(ids):
                    idx=np.flatnonzero(ids==value)
                    np.testing.assert_array_equal(idx,np.flatnonzero(tab['mask'][value]))
                    assert np.all(np.ptp(z['action'][:,sl,5][:,idx],axis=1)==0)
            assert abs(d[:,5].mean()-r.mean())<1e-6
    csvfile(ROOT/'reports/E15/chemistry.csv',results)
    for sp in ['ID','OOD']:
        for group in ['more','less','equal']:
            q=[r for r in results if r['split']==sp and r['group']==group]
            print(sp,group,'n',sum(x['n'] for x in q), 'frac, contribution, late conditional, R6',
                  round(np.mean([x['frac'] for x in q]),4),round(np.mean([x['later_contribution'] for x in q]),4),
                  round(np.average([x['later'] for x in q],weights=[x['n'] for x in q]),4),
                  round(np.average([x['observed_r6'] for x in q],weights=[x['n'] for x in q]),4))
if __name__=='__main__': diagnostic()
