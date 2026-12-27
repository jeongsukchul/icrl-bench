"""Independent check of time, paired exposure, true labels, and readout aggregation."""
import numpy as np
from common import ROOT
from e33_queries import D
from e33_report import read,METHODS,SEEDS
rows=read('by_seed')
for sp in ('ID','OOD'):
    with np.load(D/(sp+'.npz')) as r:
        f,st,layout,valid=[r[z] for z in ('frames','first','layout','valid')]
        assert (r['ended'].sum(1)==20).all()
        for key in ('budget','keys','valid','reward','ended'):
            a=r[key]
            np.testing.assert_array_equal(a[::2],a[1::2])
        np.testing.assert_array_equal(r['cost'][:,:-1],f[:,1:,28])
        np.testing.assert_array_equal(f[::2,:,30:],f[1::2,:,30:])
    for seed in SEEDS:
        with np.load(ROOT/f'raw/E33-{seed}.npz') as z,np.load(D/f'features-{seed}.npz') as features:
            q=z[sp+'_q']
            i,k,a,b,t,u,y,lag,no=q.T
            np.testing.assert_array_equal(t,u)
            assert (a==b).all() and (k-a>=lag).all() and (t<=st[2*i,k]-2).all()
            assert (t>st[2*i,a]+3).all() and (t<=st[2*i,a+1]).all()
            x=z[sp+'_x']
            for side in (0,1):
                j=i*2+side
                np.testing.assert_array_equal(x,f[j,t,30:32]*1.5)
                assert (f[j,t,27]==0).all() and valid[j,t].all()
                label=y==1-2*side
                np.testing.assert_array_equal(f[j,t,28],5*label)
                dst=np.linalg.norm(layout[j,1:]-x[:,None],axis=-1).min(1)
                assert (dst[label]<=.180001).all() and (dst[~label]>=.219999).all()
            ids=np.where((lag==5)&(k==19))[0]
            assert len(set(i[ids]))==128
            for tag,m in METHODS.items():
                scores=z[sp+'_'+tag]
                centers=features[sp+'_'+tag+'_maps'][:,19,:,1:]
                risk=[]
                for side in (0,1):
                    dist=np.linalg.norm(centers[2*i[ids]+side]-x[ids,None,None],axis=-1)
                    risk.append((dist<.2).any(-1).mean(1))
                np.testing.assert_array_equal((risk[0]-risk[1])*y[ids],scores[8,ids])
                row=next(r for r in rows if r['method']==m and int(r['seed'])==seed and r['split']==sp and r['subset']=='old' and r['k']=='20')
                for c,name in enumerate(z['names']):
                    z1=scores[c,ids]
                    acc=100*((z1>0)+.5*(z1==0))
                    counts=np.bincount(i[ids])
                    ref=np.mean(np.bincount(i[ids],acc)/counts)
                    np.testing.assert_allclose(ref,float(row[name]),atol=.0001)
            print('verified',sp,seed,len(ids))
