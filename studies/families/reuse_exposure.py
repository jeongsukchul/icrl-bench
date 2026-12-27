"""Post hoc success at the first intervention. No change to the registered rule."""
import sys
import numpy as np
from reuse_spec import *
from results import csvout

def compare(e):
    rows=[]
    for sp in SPLITS:
        for case in CONDITIONS[e]:
            for s in SEEDS:
                with np.load(raw(e,s,sp,case)) as d:
                    y=d['success']
                    r=d['reward']
                    active=d['previous']<10 if e=='E52' else (y.cumsum(2)-y)>0
                    first=active&(active.cumsum(2)==1)
                    for i,m in enumerate(METHODS[:10]):
                        base=(i//5)*5
                        np.testing.assert_array_equal(first[base],first[i])
                        if e=='E52':
                            np.testing.assert_array_equal(d['state'][i][first[i]],d['state'][base][first[i]])
                        for kind,mask in [('first',first[i]),('all',active[i])]:
                            rows.append(dict(split=sp,condition=case,seed=s,method=m,subset=kind,
                                        count=int(mask.sum()),hits=int(y[i][mask].sum()),reward_sum=float(r[i][mask].sum())))
    csvout(out(e)/'posthoc_exposure.csv',rows)
    for sp in SPLITS:
        for case in CONDITIONS[e]:
            for m in METHODS[:10]:
                sub=[q for q in rows if (q['split'],q['condition'],q['method'],q['subset'])==(sp,case,m,'first')]
                n=sum(q['count'] for q in sub)
                print(sp,case,m,n,round(100*sum(q['hits'] for q in sub)/max(n,1),3))
if __name__=='__main__':compare(sys.argv[1])
