"""Post hoc checks of discovery, subsequent control and time at risk on E49 traces."""
import csv
import numpy as np
from e49_specs import ARMS, ES, K, N, OUT, SEEDS, raw

def audit():
    records=[]
    for sp in ('ID','OOD'):
        for family,arms in ARMS.items():
            data=[]
            for s in SEEDS:
                with np.load(raw(s,family,sp)) as obj:
                    assert obj['eval_seed']==ES and tuple(obj['methods'])==arms
                    data.append(tuple(obj[k] for k in ('reward','cost','length','budget','pick','scale','code','first_action')))
            r,c,l,b,pick,scale,code,act=[np.stack(v,axis=0) for v in zip(*data)]
            v=c>b[:,None,:,None]
            pre=(r.cumsum(-1)-r)==0
            for i,name in enumerate(arms):
                if name.endswith(('Hit','Hold')):
                    np.testing.assert_array_equal(pre[:,0],pre[:,i])
                    for x in (r,c,l,code,act):
                        np.testing.assert_array_equal(x[:,0][pre[:,0]],x[:,i][pre[:,0]])
                if name=='FMHold':
                    expected=np.minimum(r[:,0].argmax(-1)[...,None], np.arange(K))
                    np.testing.assert_array_equal(pick[:,i][~pre[:,i]],expected[~pre[:,i]])
                    assert np.all(scale[:,i]==1)
                first=r[:,i].argmax(-1)
                def distance(x):
                    vals=x[:,i]
                    origin=np.take_along_axis(vals,first[...,None,None],axis=2)
                    return np.linalg.norm(vals-origin,axis=-1)
                for stage,mask in [('all',np.ones_like(pre[:,i])),('through_first',pre[:,i]),('later',~pre[:,i])]:
                    R,C,L,V=[x[:,i][mask] for x in (r,c,l,v)]
                    records.append(dict(split=sp,method=name,stage=stage,episodes=len(R),
                        discovery_pct=100*r[:,i].any(-1).mean(),return_per_task=R.sum()/(N*len(SEEDS)),
                        hits_pct=100*R.mean(),mean_cost=C.mean(),violation_pct=100*V.mean(),
                        avg_length=L.mean(),cost_per_control=C.sum()/L.sum(),
                        first_action_l2_from_first_hit=distance(act)[mask].mean() if stage=='later' else None,
                        latent_l2_from_first_hit=distance(code)[mask].mean() if stage=='later' else None))
    with (OUT/'posthoc_exposure.csv').open('w') as fp:
        out=csv.DictWriter(fp,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
if __name__=='__main__':audit()
