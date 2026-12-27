"""Independent reconstruction of E34 prefixes, query exclusions and main tables."""
import numpy as np
from scipy.spatial import cKDTree
from e34_data import PREV,D,GRID,SEEDS,NAMES,MODELS,SPLITS
from e34_report import read
from common import ROOT,note
metrics=read('by_seed')
worlds=set()
for sp in SPLITS:
    with np.load(PREV/(sp+'.npz')) as f,np.load(D/(sp+'.npz')) as a:
        x=f['frames']
        st=f['first']
        layout=f['layout']
        keys={v.tobytes() for v in layout}
        assert not worlds.intersection(keys) and len(keys)==len(x)
        worlds.update(keys)
        t=a['hit_t'];ptr=a['ptr'];end=a['end'];mem=a['mem'];xy=a['hit_xy']
        for i in range(len(st)):
            for k in (0,5,19):
                row=x[i,:st[i,k]+1]
                hit=np.where((row[:,28]==5)&(row[:,27]==0))[0]
                sl=slice(ptr[i],end[i,k])
                np.testing.assert_array_equal(t[sl],hit)
                np.testing.assert_array_equal(xy[sl],row[hit,30:32]*1.5)
                ref=np.zeros(121)
                if len(hit):
                    dist=cKDTree(xy[sl]).query(GRID)[0]
                    ref=np.exp(-dist**2/.045)
                np.testing.assert_allclose(mem[i,k],ref,atol=2e-6)
        if sp not in ('ID','OOD'):
            cnt=a['counts'];pool=a['pool']
            for i in range(len(x)):
                for k in (0,5,19):
                    for side,c in enumerate((5,0)):
                        ix=pool[i,side,:cnt[i,k,side]]
                        assert (ix>0).all() and (ix<=st[i,k]).all() and (x[i,ix,28]==c).all()
            continue
        for group,episode in (('old',20),('future',6),('near',6)):
            q=a[group+'_q']
            ii=np.where(q[:,1]==episode-1)[0]
            pos=a[group+'_x'][ii]
            pair,k,sign,step=q[ii].T
            w=np.bincount(pair)
            if group!='old':
                for p in np.unique(pair):
                    pts=np.vstack([np.zeros((1,2)),x[2*p,1:st[p*2,5]+1,30:32]*1.5])
                    assert np.all(cKDTree(pts).query(pos[pair==p])[0]>(.30 if group=='future' else .10))
            for s in SEEDS:
                with np.load(ROOT/f'raw/E34-{s}.npz') as r:
                    for tag in MODELS:
                        z=np.load(D/f'{s}-{tag}/{sp}.npy',mmap_mode='r')
                        raw=r[sp+'_'+tag+'_'+group]
                        for arm,armname in enumerate(NAMES):
                            hits=raw[arm,ii].astype(float)/128
                            for side in (0,1):
                                lane=2*pair+np.where(sign==1,side,1-side)
                                centers=z[arm,lane,k,:,1:]
                                geo=(np.square(centers-pos[:,None,None]).sum(-1).astype('d')<.04).any(-1).mean(-1)
                                assert np.array_equal(geo,hits[:,side])
                            vals=(np.sign(hits[:,0]-hits[:,1])+1)*50
                            pred=np.mean(np.bincount(pair,vals)[w>0]/w[w>0])
                            brier=((1-hits[:,0])**2+hits[:,1]**2)/2
                            ref=np.mean(np.bincount(pair,brier)[w>0]/w[w>0])
                            rec=next(row for row in metrics if row['split']==sp and row['arm']==armname and row['model']==tag and int(row['k'])==episode and row['subset']==group and int(row['seed'])==s)
                            np.testing.assert_allclose([pred,ref],[float(rec['accuracy']),float(rec['brier'])],atol=1e-8)
            note(sp,group,len(ii),'geometric and aggregate checks passed')
note('unique maps',len(worlds))
