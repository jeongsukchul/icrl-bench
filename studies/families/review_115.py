"""Exploratory reanalysis of paired archived evaluations. No training or simulation."""
import json
import numpy as np
import pandas as pd
from audit_cross_task import f, resample, D

METHODS = ('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full',
           'BCGaussian','BCFM','AdaptPoint','AdaptGaussian','AdaptFM',
           'VisitGaussian','VisitFM','EstGaussian','EstFM')

def read(i, split, checks, scores):
    e = f.ENV[i]
    title, n, k, h, *_ = f.TASKS[e]
    worlds = {}
    data = {}
    for m in METHODS:
        per = []
        for seed in f.SEEDS:
            path = f.path(i,seed,m,split)
            assert checks[path.name] == f.digest(path)
            with np.load(path) as src:
                x = dict(src)
            assert int(x['seed']) == seed and str(x['split']) == split
            assert int(x['eval_seed']) == f.eval_seed(e)
            ids = {name:x[name] for name in ('world','order','starts','keys','budget') if name in x}
            if not worlds:
                worlds = ids
            assert ids.keys() == worlds.keys() and all(np.array_equal(worlds[j],ids[j]) for j in ids)
            r, y = x['reward'].astype(float), x['success'].astype(bool)
            assert r.shape == y.shape == (n,k) and np.isfinite(r).all()
            if i==103:
                assert np.all(x['budget']==0) and np.isin(x['cost'],[0,1]).all()
                assert np.all(r+x['cost']<=1) and np.all(x['length'][(r+x['cost'])==0]==h)
            c = x.get('cost',np.full_like(r,np.nan)).astype(float)
            v = (c>x['budget'][:,None])*100. if 'budget' in x else np.full_like(r,np.nan)
            np.testing.assert_allclose([r.sum(-1).mean(),y.mean()*100,c.mean(),v.mean()],
              scores.loc[(i,split,m,str(seed)),['R','S','C','V']].astype(float), rtol=1e-7)
            per.append((r,c,v))
        data[m] = np.stack(per,axis=1)
    return data,resample(e,worlds['world'],split)

def main():
    scores = pd.read_csv(D/'scores.csv').set_index(['id','split','method','seed'])
    interactions, discovery, stages, matched = [], [], [], []
    for i,e in f.ENV.items():
        checks = {}
        for exp in (e,f.PARENTS[i],i):
            checks.update(json.loads((f.out(exp)/'check.json').read_text())['sha256'])
        title,n,k,h,*_ = f.TASKS[e]
        for sp in f.SPLITS:
            x,boot = read(i,sp,checks,scores)
            key = [title,sp,f.eval_seed(e),n,k,h]
            q = max(1,k//4)
            def contrast(label,z):
                lo,hi = np.quantile(boot(z)[1],[.025,.975])
                interactions.append([*key,label,*z.mean(1),z.mean(),lo,hi])
            a = x['AdaptFM'][0]-x['AdaptGaussian'][0]
            b = x['BCFM'][0]-x['BCGaussian'][0]
            contrast('Adapt_gap',a.sum(-1))
            contrast('BC_gap',b.sum(-1))
            contrast('Adapt_gap_minus_BC_gap',(a-b).sum(-1))
            contrast('Adapt_gap_last_minus_first_quarter',a[...,-q:].mean(-1)-a[...,:q].mean(-1))
            contrast('Adapt_gap_ep1',a[...,0])
            if i not in (102,103):
                continue
            for m,(r,c,v) in x.items():
                assert np.isin(r,[0,1]).all()
                found = (r.cumsum(-1)>0)
                count = r.sum(-1)
                first = found[...,-1].astype(float)
                repeat = count-first
                opp = found.sum(-1)-first
                discovery.append([*key,m,count.mean(),c.mean(),v.mean(),first.mean(),repeat.mean(),opp.mean(),
                                 repeat.mean()/opp.mean() if opp.mean() else np.nan])
                for label,sl in [('ep1',slice(1)),('early',slice(q)),('late',slice(-q,None)),('epK',slice(-1,None))]:
                    stages.append([*key,m,label,*[z[...,sl].mean() for z in (r,c,v)]])
            u,w = x['AdaptFM'][0],x['AdaptGaussian'][0]
            # Outcome-selected subsets for sensitivity only. Start strictly after the later discovery.
            idx = np.arange(k)
            tf = np.where(u==1,idx,k).min(-1)
            tg = np.where(w==1,idx,k).min(-1)
            for label,mask in [('both',idx>np.maximum(tf,tg)[...,None]),
                               ('same_episode',(idx>tf[...,None]) & (tf==tg)[...,None])]:
                for si,seed in [(slice(None),'all'),*enumerate(f.SEEDS)]:
                    included = mask[si]
                    for m in ['AdaptFM','AdaptGaussian']:
                        values = [z[si][included].mean() if included.any() else np.nan for z in x[m]]
                        matched.append([*key,label,seed,m,included.any(-1).sum(),included.sum(),*values])
            first = u.max(-1)-w.max(-1)
            contrast('Adapt_discovery_gap',first)
            contrast('Adapt_repeat_gap',a.sum(-1)-first)
    cols = ['task','split','eval_seed','n','K','H']
    for file,rows,names in [('matched',matched,'criterion seed method pairs episodes R_per_ep C V'),
                            ('contrasts',interactions,'contrast s42 s43 s44 delta lo hi'),
                            ('discovery',discovery,'method R C V discovered repeated opportunities conditional_repeat'),
                            ('stages',stages,'method period R_per_ep C V')]:
        pd.DataFrame(rows,columns=cols+names.split()).to_csv(D/f'review115_{file}.csv',index=False,float_format='%.9g')

if __name__ == '__main__':
    main()
