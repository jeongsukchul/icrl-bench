"""E19. Frozen linear probes fitted on development histories, scored on new tasks."""
import numpy as np
from config_next import SEEDS, SPLITS, ROOT, BASE, EVAL, save
from tables import tensors, evaluate, curve, add, finish, table

def features(a):
    h,z,e=a['h'],a['z'],a['e']
    prior=a['seen']
    assert h.shape==(256,20,64) and e.shape==(256,20,8) and z.shape==(256,20,32)
    np.testing.assert_array_equal(prior,(a['reward'].cumsum(1)-a['reward'])>0)
    np.testing.assert_array_equal(e[...,0],prior)
    donor=np.full(prior.shape,-1)
    for k in range(20):
        for hit in (0,1):
            ix=np.flatnonzero(prior[:,k]==hit)
            if len(ix)<2:continue
            order=ix[np.argsort(a['budgets'][ix],kind='stable')]
            donor[order,k]=np.roll(order,-1)
    keep=donor>=0
    assert not (donor==np.arange(256)[:,None]).any()
    shuffled=z[donor.clip(min=0),np.arange(20)]
    truth=np.broadcast_to(a['truth'][:,None],z.shape)
    g=a['layouts'][:,0].astype(float)
    direction=g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-10)
    y=np.concatenate((g,a['truth'],direction),axis=1)
    y=np.broadcast_to(y[:,None,:],(256,20,36))
    primary=keep&(~prior)&np.isin(np.arange(20),[1,2,3,4])
    pair=lambda b:np.concatenate((h,b),axis=-1)
    xx=dict(h=h,hz=pair(z),h_donor=pair(shuffled),z=z,e=e,h_true=pair(truth))
    return xx,y,primary,keep,donor

def ridge(x,y,active):
    weights=active/np.maximum(active.sum(1,keepdims=True),1)
    w=weights[active,None]/weights.sum()
    def scale(t):
        v=t[active].astype(float)
        mu=(w*v).sum(0)
        std=np.sqrt((w*(v-mu)**2).sum(0))
        std[std<1e-10]=1.
        return (v-mu)/std,mu,std
    X,u,s=scale(x)
    Y,v,t=scale(y)
    coef=np.linalg.solve(X.T@(w*X)+.01*np.eye(X.shape[1]), X.T@(w*Y))
    def predict(data):
        return ((data.astype(float)-u)/s)@coef*t+v
    return predict, v

def masked_avg(arr,mask,axis):
    n=mask.sum(axis)
    return np.where(mask,arr,0.).sum(axis)/np.maximum(n,1)

def diagnostics(seed,tag,files,curves,checks,subgroups):
    dev=tensors('E19',seed,'dev',tag,files)
    with np.load(BASE/'raw'/f'E10{tag}-{seed}-ID.npz') as orig:
        for field in ['reward','cost','length']:
            np.testing.assert_array_equal(dev[field],orig[field][0])
    xs,y,fit,_,_=features(dev)
    regressors={m:ridge(x,y,fit) for m,x in xs.items()}
    result={}
    for sp in SPLITS:
        a=tensors('E19',seed,sp,tag,files)
        assert all(dev[k]==a[k] for k in ['actor','adapter','teacher'])
        X,Y,mask,keep,donor=features(a)
        valid=mask.any(1)
        count=int(valid.sum())
        out=curve(evaluate(a['reward'],a['cost'],a['budgets']))
        entry=dict(mask=mask,keep=keep,donor=donor)
        metrics={}
        for m in X:
            predict,v=regressors[m]
            loss=(predict(X[m])-Y)**2
            err=loss[...,:2].mean(-1)
            avg=((v[:2]-Y[...,:2])**2).mean(-1)
            code=loss[...,2:34].mean(-1)
            direction=loss[...,34:].mean(-1)
            entry[m]=err
            values=dict(out,goal_mse=masked_avg(err,keep,0),mean_baseline_mse=masked_avg(avg,keep,0),
                       code_mse=masked_avg(code,keep,0),direction_mse=masked_avg(direction,keep,0),
                       tasks=keep.sum(0),undiscovered=(keep&~a['seen']).sum(0))
            add(curves,sp,tag+'_'+m,seed,values)
            for seen in (True,False):
                layer=keep&(a['seen']==seen)
                for k,n in enumerate(layer.sum(0)):
                    subgroups.append(dict(split=sp,student=tag,seed=seed,method=m,k=k+1,prior_hit=seen,n=n,
                        mse=err[layer[:,k],k].mean() if n else None))
            d=masked_avg(err,mask,1)
            metrics[m]=np.where(valid,d,np.nan)
            metrics['constant']=np.where(valid,masked_avg(avg,mask,1),np.nan)
            checks.append(dict(split=sp,student=tag,seed=seed,probe=m,
                         fit_tasks=int(fit.any(1).sum()),test_tasks=count,rows=int(mask.sum()),
                         omitted=int((~keep).sum()),goal_mse=float(d[valid].mean()),
                         constant_mse=float(np.nanmean(metrics['constant'])),
                         code_mse=float(masked_avg(code,mask,1)[valid].mean()),
                         direction_mse=float(masked_avg(direction,mask,1)[valid].mean())))
        save(ROOT/'reports/E19'/f'paired-{tag}-{seed}-{sp}.npz',**entry)
        result[sp]=metrics
    return result

def compare(data,sp,tag):
    rng=np.random.default_rng([EVAL['E19'],1919,SPLITS.index(sp)])
    ix=rng.integers(256,size=(5000,256))
    ms,dist={},{}
    for name in data[0][sp]:
        x=np.stack([d[sp][name] for d in data])
        ms[name]=np.nanmean(x,axis=1)
        dist[name]=np.nanmean(x[:,ix],axis=2).mean(0)
    rows=[]
    for a,b in [('hz','h'),('hz','h_donor'),('h_true','h'),('z','h'),('h','constant'),('z','constant'),('e','constant')]:
        delta=100*(1-ms[a].mean()/ms[b].mean())
        lo,hi=np.quantile(100*(1-dist[a]/dist[b]),[.025,.975])
        rows.append(dict(split=sp,student=tag,arm=a,base=b,metric='MSE_reduction_pct',
                       delta=delta,low=lo,high=hi,**dict(zip(('s42','s43','s44'),100*(1-ms[a]/ms[b])))))
    return rows

def decision(contrasts,checks,tag):
    a,b,positive=[r for r in contrasts if r['student']==tag and r['split']=='OOD'][:3]
    few=any(min(r['fit_tasks'],r['test_tasks'])<128 for r in checks if r['student']==tag)
    if few or positive['delta']<5:return 'on hold (sensitivity or sample size)'
    if a['delta']>=5 and min(a['low'],b['low'],a['s42'],a['s43'],a['s44'])>0:return 'supported'
    if a['high']<5:return '5% linear gain rejected'
    return 'on hold'

def main():
    files,curves,checks,subgroups,rows={},[],[],[],[]
    for tag in ('goal','raw'):
        data=[diagnostics(s,tag,files,curves,checks,subgroups) for s in SEEDS['E19']]
        for sp in SPLITS:rows.extend(compare(data,sp,tag))
    table(ROOT/'reports/E19/subgroups.csv',subgroups)
    finish('E19',files,curves,rows,checks,{t:decision(rows,checks,t) for t in ('goal','raw')})

if __name__=='__main__':main()
