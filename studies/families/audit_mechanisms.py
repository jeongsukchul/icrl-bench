"""Exploratory analyses. Reads only verified evaluations, one common set of worlds per split."""
import numpy as np
import pandas as pd
import json
import feedback_spec as f
from audit_cross_task import D,ref
def main():
    score=pd.read_csv(D/'scores.csv')
    delta=pd.read_csv(D/'deltas.csv')
    diag=[]
    grp=[]
    budget=[]
    for i,e in f.ENV.items():
        task,n,k,h,*_=f.TASKS[e]
        for s in f.SEEDS:
            if e==90:
                for g in ('FM','Point','Gaussian'):
                    assert f.digest(f.modeldir(101,s)/'Adapt.msgpack')==f.digest(f.modeldir(111,s)/f'Visit{g}.msgpack')
            for m in ref:
                z=f.modeldir(e,s)/m
                train=json.loads(z.with_suffix('.json').read_text())['rows'][-1]
                budget.append([task,m,s,*[train['train/'+a] for a in ('updates','labels','fresh_steps','loss')]])
                for row in json.loads(z.with_suffix('.diag.json').read_text())['rows']:
                    diag.append(dict(task=task,method=m,seed=s,**row))
        for sp in f.SPLITS:
            frame=score.query('id==@i & split==@sp & seed=="mean"')
            for r in frame.itertuples():
                if r.method not in f.METHODS:continue
                for seed in f.SEEDS:
                    with np.load(f.path(i,seed,r.method,sp)) as a:
                        w=a['world']
                        groups=np.full(n,'all')
                        if i==103:groups=np.array(['lower','middle','upper'])[w[:,0].astype(int)]
                        if i in (105,106,107):
                            d=int(task[4:])
                            groups=np.select([(w==0).any(1)|(w==d-1).any(1),np.min(np.minimum(w,d-1-w),axis=1)<=d*.2],['edge','near'],default='inner')
                        if i in (108,109):
                            groups=np.where(np.linalg.norm(w[:,-1],axis=-1)>.17,'final_far','final_near')
                        if i==111:groups=np.where(np.array([len(set(u)) for u in a['order']])==3,'3axes','other')
                        if i==102:groups=np.where(a['budget']<np.median(a['budget']),'low_budget','high_budget')
                        if i==112:groups=np.where(w[:,0,3]<0,'left','right')
                        for cat in np.unique(groups):
                            keep=groups==cat
                            rew=a['reward'][keep].astype(float)
                            suc=a['success'][keep].astype(bool)
                            c=v=np.nan
                            if 'cost' in a:
                                c=a['cost'][keep].mean()
                                v=100*(a['cost'][keep]>a['budget'][keep,None]).mean()
                            grp.append([task,sp,r.method,seed,cat,int(keep.sum()),rew.sum(1).mean(),100*suc.mean(),c,v,
                                        100*suc.any(1).mean(),rew[suc].mean() if suc.any() else np.nan])
    pd.DataFrame(grp,columns='task split method seed group n R S C V D hitR'.split()).to_csv(D/'groups.csv',index=False)
    pd.DataFrame(diag).to_csv(D/'probes.csv',index=False)
    pd.DataFrame(budget,columns='task method seed updates labels fresh loss'.split()).to_csv(D/'training.csv',index=False)
    ranks=[]
    for (task,sp),q in score[score.method.isin(f.METHODS)].groupby(['task','split']):
        for name,eligible in [('Full',ref),('18',f.METHODS)]:
            t=q[q.method.isin(eligible)].pivot(index='method',columns='seed',values='R')
            if len(t)!=len(eligible): continue
            z=t.idxmax()
            s=t.drop(columns='mean')
            loo=(s.sum(1).to_numpy()[:,None]-s)/2
            ranks.append([task,sp,name,z['mean'],*[z[str(v)] for v in f.SEEDS],sum(z['mean']==z[str(v)] for v in f.SEEDS),int((loo.idxmax()==z['mean']).sum()),(s.rank().corr().to_numpy().sum()-3)/6])
    pd.DataFrame(ranks,columns='task split panel winner s42 s43 s44 winner_count leave_one_out rank_corr'.split()).to_csv(D/'ranks.csv',index=False)
    for i in range(102,113):
        if (f.ROOT/f'reports/E{i}.md').exists():
            official=pd.read_csv(f.out(i)/'paired.csv')
            for row in official[official.metric=='return'].itertuples():
                u=delta[(delta.id==i)&(delta.split==row.split)&(delta.A==row.method)&(delta.B==row.reference)]
                if len(u):np.testing.assert_allclose(u.iloc[0][['s42','s43','s44']].astype(float),[row.s42,row.s43,row.s44],rtol=1e-5,atol=1e-4)
if __name__=='__main__':main()
