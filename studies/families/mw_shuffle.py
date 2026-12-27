"""Post-hoc coordinate diagnostic. Average every non-self history at equal k with the same draw."""
from common import *
from mw_fit import W, weights
from csv import writer
D=ROOT/'reports/E28'
def decoded(m,s,h,n):
    w=weights('fm' if m=='fm' else 'gaussian',s)
    def mlp(x):
        for i in (0,2):
            x=x@w[i].T+w[i+1]
            x=x/(1+np.exp(-np.clip(x,-60,60)))
        return x@w[4].T+w[5]
    if m=='fm':
        z=n.copy()
        for k in range(16):
            z+=mlp(np.c_[h,z,np.full(len(h),k/16)].astype('f'))/16
    else:
        p=mlp(h); z=p[:,:2]
        if m!='mean':z=z+n*np.exp(np.clip(p[:,2:],-3,1))
    return [0.,.85]+np.clip(z,-1.6,1.6)*[.1,.05]
def audit(sp,m,s):
    d=np.load(W/f'{sp}-{m}-{s}.npz')
    noise=np.stack([np.random.default_rng([2026122428,i,s]).standard_normal((10,2)) for i in range(50)])
    vals=[]
    for k in range(5,10):
        h=np.zeros_like(d['summary'])
        h[:,:k]=d['summary'][:,:k]
        bank=np.vstack((h.reshape(50,-1),np.zeros((1,120),'f')))
        y=decoded(m,s,np.tile(bank,(50,1)),np.repeat(noise[:,k],51,axis=0)).reshape(50,51,2)
        np.testing.assert_allclose(y[np.arange(50),np.arange(50)],d['goals'][:,k],atol=.00001)
        dist=np.linalg.norm(y-d['targets'][:,k,None],axis=-1)*100
        own=np.diag(dist)
        others=(dist[:,:50].sum(1)-own)/49.
        vals.append(np.stack((own,dist[:,-1],others)))
    return np.mean(vals,axis=0)
rows=[]
pack={}
for sp in SPLITS:
    for m in ['mean','gaussian','fm']:
        a=np.stack([audit(sp,m,s) for s in [42,43,44]])
        pack[sp+'_'+m]=a
        true,empty,others=a.mean(0)
        for name,delta in [('own - empty',true-empty),('own - other',true-others)]:
            idx=np.random.default_rng(20261228).integers(50,size=(10000,50))
            lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
            rows.append([sp,m,name,true.mean(),empty.mean(),others.mean(),delta.mean(),lo,hi])
            print(sp,m,name,np.round(rows[-1][3:],3))
write(D/'xy_task.npz',**pack)
with (D/'matched_xy.csv').open('w') as f:
    w=writer(f);w.writerow(['split','method','contrast','own_cm','blank_cm','other_cm','diff_cm','p025','p975']);w.writerows(rows)
