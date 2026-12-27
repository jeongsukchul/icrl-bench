"""Independent check: recompute classification geometrically and group by test task."""
import numpy as np
import json
from common import ROOT
from e32_report import D, read_csv, sha
for s in (42,43,44):
    path=ROOT/f'raw/E32-{s}.npz'
    assert sha(path)==json.loads((D/'checksums.json').read_text())[path.name]
    with np.load(path) as p, np.load(ROOT/f'tmp/E32-{s}-features.npz') as f:
        for m,method in [('G','Gaussian'),('F','FM')]:
            maps=f[m+'_maps']
            idx={t:i for i,t in enumerate(p['test'])}
            for signal in ('hazard','goal'):
                q=p[signal+'_q']
                z=p[m+'_'+signal]
                xy=p[signal+'_xy']
                for start in range(0,len(q),384):
                    ix=slice(start,start+384)
                    ids=np.array([idx[t] for t in q[ix,0]])
                    for off,col in [(0,8),(1,13)]:
                        centers=maps[(ids-off)%82,q[ix,1]]
                        rates=[]
                        for a in (0,1):
                            dist=np.linalg.norm(centers-xy[ix,a,None,None,:],axis=-1)
                            hit=(dist[:,:,0]<=.30) if signal=='goal' else (dist[:,:,1:]<.20).any(-1)
                            rates.append(hit.mean(1))
                        pos,neg=rates
                        np.testing.assert_array_equal(1-pos,z[col,ix])
                        np.testing.assert_array_equal(neg,z[col+1,ix])
                        np.testing.assert_array_equal(.5+.5*np.sign(pos-neg),z[col+3,ix])
                for row in read_csv('by_seed.csv'):
                    if row['method']!=method or int(row['seed'])!=s or row['signal']!=signal:continue
                    flag=row['lag']
                    if flag=='five_plus':mask=q[:,1]-q[:,2]>=5
                    elif flag.startswith('k'):mask=q[:,1]==int(flag[1:])-1
                    else:continue
                    ids=np.unique(q[mask,0])
                    assert len(ids)==int(row['tasks'])
                    a=np.mean([z[:,mask&(q[:,0]==i)].astype(float).mean(axis=1) for i in ids],axis=0)
                    np.testing.assert_allclose(100*a,[float(row[k]) for k in p['metrics']],atol=1e-7)
    print(s,'verified')
