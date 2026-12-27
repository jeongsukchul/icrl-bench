"""Independent raw replay of the candidate selection rule, totals, and receipts."""
import json
import numpy as np
from allmax_spec import (ID, METHODS, SEEDS, SOURCES, SPLITS, ROOT, read, raw, out, EVAL)
from reward_transfer import route

d=out(ID)
records=json.loads((d/'entries.json').read_text())
assert len(records)==len({a['id'] for a,_ in records})==63
for meta,rows in records:
    receipt=json.loads((ROOT/'reports/wandb'/(meta['id']+'.json')).read_text())
    assert receipt['length']==len(rows)==20 and receipt['sha']==meta['config']['data_sha256']
print('63/63 W&B receipts verified')
for sp in SPLITS:
    world=route(EVAL,sp)
    print(sp,'method R C Cmean V% | post hoc: gates(k=1), gates(before first success incl hit), true gate absent % (before hit), gates(after hit)')
    for m in METHODS:
        values=[]; coverage=[]; success=[]; absent=[]
        for s in SEEDS:
            a=read(raw(ID,s,m,sp))
            for key in ('world','starts'): np.testing.assert_array_equal(a[key],world[key])
            r,c=a['reward'].astype(float),a['cost'].astype(float)
            v=a['budget']<c
            real=np.stack([r.cumsum(1),c.cumsum(1),c.cumsum(1)/np.arange(1,21),v.cumsum(1)*100/np.arange(1,21)],-1)
            np.testing.assert_allclose(real,read(d/f's{s}/metrics.npz')[sp+m][...,3:])
            values.append(real[:,-1])
            if m in SOURCES:
                # Ordering by max(0.5, error) ties all accepted candidates, keeping their input order.
                ix=np.maximum(.5,a['errors']).argmin(2)
                z=np.take_along_axis(a['draws'],ix[:,:,None,:],axis=2)[:,:,0,:]
                np.testing.assert_array_equal(a['selected'],z)
                gates=a['draws'][...,0]
                coverage.append(1+np.count_nonzero(np.diff(np.sort(gates,axis=2),axis=2),axis=2))
                success.append((r.cumsum(1)-r)>0)
                absent.append(~(gates==world['world'][:,0,None,None]).any(2))
        print(m,np.mean(values,(0,1)),end=' ')
        if coverage:
            g=np.stack(coverage)
            post=np.stack(success)
            print('|',g[:,:,0].mean(),g[~post].mean(),100*np.stack(absent)[~post].mean(),g[post].mean())
        else:print()
