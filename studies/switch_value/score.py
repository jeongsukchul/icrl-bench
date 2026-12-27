"""Offline decisions from paired branches. Outcomes never enter the test-time selector."""
import csv
import sys
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from common import EXPERIMENTS, ROOT, SC, SEEDS, SPLITS, METHODS, digest

def top(x):
    assert np.isfinite(x).all() and len(x)%4==0
    n=len(x)//4
    cut=np.sort(x)[-n]
    high=x>cut
    tied=x==cut
    p=high.astype(float)+tied*((n-high.sum())/tied.sum())
    assert np.isclose(p.sum(),n) and np.all((0<=p)&(p<=1))
    return p

def prep(exp,z):
    r=z['r'][0,:,:5]
    fail=(r<15 if exp in ('E15','E16') else r<=0)
    feats=[r,fail,z['length'][0,:,:5]]
    if exp=='E13':
        feats.extend([z['cost'][0,:,:5],np.broadcast_to(z['budget'][:,None],r.shape)])
    return np.stack(feats,-1).astype(float),fail

def fit(dev,exp):
    x,_=prep(exp,dev)
    mu=x.mean(0)
    std=x.std(0)
    scale=np.where(std>1e-8,std,1)
    def design(feat,last=False):
        z=(feat-mu)/scale
        if last:
            z=z[:,4:]
        return np.column_stack((np.ones(len(feat)),z.reshape(len(z),-1)))
    y=(dev['r'][1,:,5:]-dev['r'][0,:,5:]).sum(-1)
    f=(dev['r'][0,:,5]<15 if exp in ('E15','E16') else dev['r'][0,:,5]<=0).astype(float)
    def ridge(a):
        return np.linalg.solve(a.T@a+10*np.diag(np.arange(a.shape[1])>0),a.T@y)
    a=design(x)
    v=ridge(a)
    l=ridge(design(x,True))
    def objective(w):
        logit=a@w
        return (np.logaddexp(0,logit)-f*logit).sum()+5*w[1:]@w[1:],a.T@(expit(logit)-f)+10*np.r_[0,w[1:]]
    sol=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=500,ftol=1e-13))
    assert sol.success
    w=sol.x
    def predict(x,fail):
        a=design(x)
        r=fail.sum(1)
        risk=expit(a@w)
        value=a@v
        last=design(x,True)@l
        probs=np.array([np.zeros(len(r)),np.ones(len(r)),r>=3,r>=4,fail[:,-1],
                        top(last),np.full(len(r),.25),top(r),top(risk),top(value)])
        return probs,dict(value=value,risk=risk,last=last)
    return predict,dict(mean=mu,scale=scale,value_weights=v,last_weights=l,risk_weights=w)

def load(exp,s,sp):
    _,k,h,n,es=SC[exp]
    path=ROOT/'raw'/f'{exp}-{s}-{sp}.npz'
    with np.load(path,allow_pickle=False) as fn:
        z=dict(fn)
    assert z['seed']==s and z['exp']==exp and z['split']==sp and z['eval_seed']==es-100*(sp=='dev')
    meta=json.loads(str(z['provenance']))
    assert meta['code']==digest(EXPERIMENTS/(exp+'.py'))
    if sp=='dev' and s==42:
        assert meta['aa']
    r,l=z['r'],z['length']
    assert r.shape==l.shape==(2,n,k) and np.all((l>=1)&(l<=h))
    assert np.isfinite(r).all()
    for field in ['length','r']+(['cost'] if exp=='E13' else ['action','outcome','index'] if exp in ('E15','E16') else []):
        np.testing.assert_array_equal(z[field][0,:,:5],z[field][1,:,:5])
    if exp=='E13':
        assert z['budget'].shape==(n,) and np.isfinite(z['budget']).all()
        assert np.isin(r,[0.,1.]).all() and np.isfinite(z['cost']).all() and (z['cost']>=0).all()
    if exp=='E14':
        assert len(set(z['world']))==256
        np.testing.assert_allclose(r,(r>0)*(1-.9*l/h),atol=2e-6)
    if exp in ('E15','E16'):
        np.testing.assert_array_equal(z['world'],np.tile(np.arange(48),32))
        assert (l==2).all() and np.isin(r,[-1.,1.,15.]).all()
        with np.load(ROOT.parent/'alchemy_p9_1216/control.npz') as tab:
            axes=np.repeat(z['order'],48,axis=0)
            ix=(z['world'][:,None],axes,z['action'])
            for f,g in [('r','r'),('outcome','t')]:
                np.testing.assert_array_equal(z[f],tab[g][ix])
    return z

def eval_metrics(p,z):
    def weighted(v):
        return v[0][None]+p[...,None]*(v[1]-v[0])[None]
    r=weighted(z['r'])
    n=r.shape[-1]
    if 'cost' in z:
        c=weighted(z['cost'].astype(float))
        vio=weighted((z['cost']>z['budget'][None,:,None]).astype(float))*100.
    else:
        c=vio=np.zeros_like(r)
    return np.stack([r,c,vio,r.cumsum(2),c.cumsum(2),c.cumsum(2)/np.arange(1,n+1),
                     vio.cumsum(2)/np.arange(1,n+1)],-1)

def interval(delta,exp):
    # One weight per task across all seeds. Crossed rule and noise/order resampling for Alchemy.
    rng=np.random.default_rng(20261217)
    def resample(n):
        return rng.multinomial(n,np.ones(n)/n,size=5000)/n
    a=delta.mean(axis=0)
    if exp in ('E15','E16'):
        dist=((resample(32)@a.reshape(32,48))*resample(48)).sum(-1)
    else:
        dist=resample(256)@a
    return list(np.quantile(dist,[.025,.975]))

COLUMNS=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
def csvfile(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def score(exp):
    dest=ROOT/'reports'/exp
    dest.mkdir(exist_ok=True,parents=True)
    curves=[]
    table=[]
    contrasts=[]
    arrays={}
    manifest={}
    ref={}
    for seed in SEEDS:
        z={sp:load(exp,seed,sp) for sp in SPLITS}
        if exp!='E15':
            ws=[set(map(bytes,np.ascontiguousarray(t['world']).reshape(len(t['world']),-1))) for t in z.values()]
            assert sum(map(len,ws))==len(set.union(*ws))
        else:
            np.testing.assert_array_equal(np.sort(z['ID']['order']),np.sort(z['OOD']['order']))
            assert not np.array_equal(z['dev']['noise'],z['ID']['noise'])
        for sp in SPLITS:
            t=z[sp]
            for field in ('world','budget','noise','world_key','order','gumbel'):
                if field in t:
                    np.testing.assert_array_equal(ref.setdefault((sp,field),t[field]),t[field])
            name=f'{exp}-{seed}-{sp}.npz'
            manifest[name]=digest(ROOT/'raw'/name)
        model,weights=fit(z['dev'],exp)
        for sp in SPLITS[1:]:
            t=z[sp]
            p,scores=model(*prep(exp,t))
            assert p.shape==(len(METHODS),SC[exp][3])
            v=eval_metrics(p,t)
            arrays[sp,seed]=(v,p)
            np.savez_compressed(dest/f'{seed}-{sp}.npz',methods=METHODS,prob=p,**weights,**scores)
    for sp in SPLITS[1:]:
        v,p=[np.stack(a) for a in zip(*(arrays[sp,s] for s in SEEDS))]
        m=v.mean(2)
        for idx,method in enumerate(METHODS):
            for seed,arr,prob in list(zip(SEEDS,m[:,idx],p[:,idx]))+[('mean',m[:,idx].mean(0),p[:,idx])]:
                for k,metrics in enumerate(arr,1):
                    line=dict(split=sp,method=method,seed=seed,k=k,switch_pct=100*prob.mean())
                    for j,(col,val) in enumerate(zip(COLUMNS,metrics)):
                        line[col]=float(val) if exp=='E13' or j in (0,3) else 'NA'
                    curves.append(line)
                table.append(dict(**line,ep6=arr[5,0],later=arr[6:,0].sum()))
        for other in METHODS[:-1]:
            idx=METHODS.index(other)
            delta=v[:,-1]-v[:,idx]
            d=delta[:,:,-1,3]
            low,high=interval(d,exp)
            contrast=dict(split=sp,baseline=other,delta=d.mean(),low=low,high=high,
                          **{f's{s}':float(x) for s,x in zip(SEEDS,d.mean(1))},
                          immediate=delta[:,:,5,0].mean(),later=delta[:,:,6:,0].sum(-1).mean(),
                          cost=delta[:,:,-1,5].mean() if exp=='E13' else 'NA',
                          violation=delta[:,:,-1,6].mean() if exp=='E13' else 'NA')
            assert np.isclose(contrast['immediate']+contrast['later'],contrast['delta'])
            contrasts.append(contrast)
    primary=[q for q in contrasts if q['baseline'] in ('fail25','random25')]
    agree=lambda r,sign: all(sign*r[f's{s}']>0 for s in SEEDS)
    good=all((r['low']>0 and agree(r,1)) if r['split']=='OOD' else r['delta']>=0 for r in primary)
    safe=exp!='E13' or all(r['cost']<=.25 and r['violation']<=.5 for r in primary)
    bad=any(r['high']<0 and agree(r,-1) for r in primary if r['split']=='OOD')
    verdict='supported' if good and safe else 'rejected' if bad else 'on hold'
    csvfile(dest/'curves.csv',curves)
    csvfile(dest/'summary.csv',table)
    csvfile(dest/'contrasts.csv',contrasts)
    (dest/'verified.json').write_text(json.dumps(dict(verdict=verdict,safety_guard=safe if exp=='E13' else None,
         manifest=manifest),ensure_ascii=False,indent=2))
    print(exp,verdict,primary,flush=True)
if __name__=='__main__':
    for exp in sys.argv[1:]:
        score(exp)
