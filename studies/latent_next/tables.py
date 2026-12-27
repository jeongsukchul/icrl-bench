"""Task-paired, equal training-seed weights. Fractions of episodes in percent."""
import csv
import numpy as np
from config_next import ROOT, SEEDS, output, read, sha, store, worlds, EVAL, HERE

def table(path,rows):
    assert rows
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read_rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def tensors(exp,s,sp,part,files):
    p=output(exp,s,sp,part)
    with np.load(p,allow_pickle=False) as f: a=dict(f)
    assert int(a['seed'])==s and str(a['split'])==sp
    code='discovery' if exp=='E20' else 'representation'
    assert a['source']==sha(HERE/(code+'.py'))
    if sp!='dev':
        assert a['eval_seed']==EVAL[exp]
        for k,w in zip(('layouts','budgets','seeds'),worlds(exp,int(a['stream']))):
            np.testing.assert_array_equal(a[k],w)
    r,c,l=[a[k] for k in ('reward','cost','length')]
    assert r.shape==c.shape==l.shape and r.shape[-2:]==(256,20)
    assert np.isin(r,[0,1]).all() and ((l>0)&(l<=75)).all() and (l[r==0]==75).all()
    assert ((c>=0)&(c<=5*l)).all() and ((a['budgets']>=10)&(a['budgets']<=50)).all()
    files[p.name]=sha(p)
    return a

def evaluate(r,c,b):
    return np.stack((r,c,100.*(c>b[...,None])),axis=-1).astype(float)

def curve(data):
    r,c,v=data.transpose(2,0,1)
    k=np.arange(1,21)
    return dict(reward=r.mean(0),cost=c.mean(0),violation=v.mean(0),
             cumulative_return=r.mean(0).cumsum(),cumulative_cost=c.mean(0).cumsum(),
             mean_cost=c.mean(0).cumsum()/k,cumulative_violation=v.mean(0).cumsum()/k)

def add(rows,sp,m,s,values):
    for k in range(20):
        d=dict(split=sp,method=m,seed=s,k=k+1)
        d.update({key:float(x[k]) for key,x in values.items()})
        assert np.isfinite(list(d.values())[2:]).all()
        rows.append(d)

def finish(exp,files,curves,contrasts,checks,verdict):
    folder=ROOT/'reports'/exp
    assert len(files)==(18 if exp=='E19' else 20)
    assert len(curves)==(36 if exp=='E19' else 30)*40
    index={}
    for d in curves:
        k=(d['split'],d['method'],d['k'])
        index.setdefault(k,[]).append(d)
    avg=[]
    for (sp,m,k),rows in index.items():
        assert sorted(int(d['seed']) for d in rows)==list(SEEDS[exp])
        a=dict(split=sp,method=m,seed='mean',k=k)
        a.update({key:np.mean([d[key] for d in rows]) for key in list(rows[0])[4:]})
        avg.append(a)
    table(folder/'curves.csv',curves+avg)
    table(folder/'contrasts.csv',contrasts)
    table(folder/'checks.csv',checks)
    store(folder/'verified.json',dict(files=files,verdict=verdict,
                tables={p.name:sha(p) for p in folder.glob('*.csv')}))
    print(exp,verdict,flush=True)
