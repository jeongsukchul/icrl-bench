"""Exploratory played-history versus blank-history XY error under identical random numbers."""
import csv
from mw_fit import W,predict
from common import *
D=ROOT/'reports/E28'
out=[]
measures=['return','cumulative_return','hit_pct','last_reward_10_pct','xy_cm','empty_xy_cm','abs_target_x_cm','abs_guess_x_cm']
for sp in SPLITS:
    for method in ('center','oracle','mean','gaussian','fm'):
        all_=[]
        for s in ([0] if method in ('center','oracle') else [42,43,44]):
            d=np.load(W/f'{sp}-{method}-{s}.npz')
            y=d['targets']
            assert y.shape==(50,10,2)
            if sp=='OOD':
                ID=np.load(W/f'ID-{method}-{s}.npz')
                np.testing.assert_allclose(ID['targets'][:,:,1],y[:,:,1])
                np.testing.assert_allclose(ID['summary'][:,:,2:4],d['summary'][:,:,2:4])
                assert .11<=abs(y[:,:,0]).min() and abs(y[:,:,0]).max()<=.15
            else:assert abs(y[:,:,0]).max()<=.10
            a=d['goals']
            err=np.linalg.norm(a-y,axis=2)
            np.testing.assert_allclose(err,d['error'])
            end=(d['summary'][:,:,-2]==10.)
            assert np.all(~end|d['success'])
            blank=a.copy()
            if s:
                for i in range(50):
                    rng=np.random.default_rng([2026122428,i,s])
                    for k in range(10):
                        z=rng.standard_normal(2)
                        for empty in [True,False]:
                            h=np.zeros((10,12),np.float32)
                            if not empty:h[:k]=d['summary'][i,:k]
                            g=np.array([0.,.85])+np.array([.1,.05])*np.clip(predict(method,s,h,k,None,z),-1.6,1.6)
                            if empty:blank[i,k]=g
                            else: np.testing.assert_allclose(a[i,k],g,atol=1.e-6)
            stats=np.stack([d['R'],np.cumsum(d['R'],1),d['success']*100,end*100,err*100,np.linalg.norm(blank-y,axis=2)*100,abs(y[:,:,0])*100,abs(a[:,:,0])*100],axis=-1)
            all_.append(stats)
            for k,row in enumerate(stats.mean(0),1):out.append([sp,method,s,k,*row])
        avg=np.mean(all_,(0,1))
        print(sp,method,'1/6–10 hit, last10, xy, blank, target x, guess x',avg[0,2:].round(2),avg[5:,2:].mean(0).round(2))
with (D/'audit.csv').open('w') as file:
    writer=csv.writer(file)
    writer.writerow(['split','method','seed','episode',*measures]);writer.writerows(out)
