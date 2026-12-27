"""Post-registration descriptive checks from the exact environment action array."""
from settings import *
from tables import table
from analysis import ratios
import warnings

windows=((0,1),(0,15),(15,30),(30,45),(45,60),(60,75),(0,75))

def summarize(seed,sp):
    ls,acts,stats=[],[],[]
    for t in STREAM[sp]:
        with np.load(output(seed,sp,t)) as z:
            miss=z['reward'][0,:,:5].sum(1)==0
            ls.append(z['length'][:,miss,5:])
            acts.append(z['actions'][:,miss])
            fields=z['fields']
            stats.append(z['diagnostics'][:,miss,5])
    l=np.concatenate(ls,axis=1)
    a=np.concatenate(acts,axis=1)
    dg=np.concatenate(stats,axis=1)
    starts=l.cumsum(2)-l+375
    out=[]
    for i,m in enumerate(METHODS):
        idx=starts[i,:,:,None]+np.arange(75)
        enabled=np.arange(75)<l[i,:,:,None]
        drawn=a[i,np.arange(l.shape[1])[:,None,None],idx].astype(float)
        assert enabled.sum()==l[i].sum()
        for x,y in windows:
            keep=enabled & ((np.arange(75)>=x)&(np.arange(75)<y))
            for k in [-1,*range(15)]:
                v=drawn[keep] if k==-1 else drawn[:,k][keep[:,k]]
                cov=v.var(0,ddof=1) if len(v)>1 else (np.nan,np.nan)
                out.append(dict(split=sp,method=m,seed=seed,k=k+6 if k>=0 else '6-20',window=f'{x+1}-{y}',
                   n=len(v),var_x=cov[0],var_y=cov[1],act_var=sum(cov)))
    return out,[dict(zip(fields,d.astype(float).T)) for d in dg]

def main():
    integrity()
    rows,checks=[],[]
    for sp in SPLITS:
        batch=[]
        for seed in SEEDS:
            detail,data=summarize(seed,sp)
            rows.extend(detail)
            batch.append(data)
            for method,d in zip(METHODS[2:],data):
                checks.append(ratios(sp,method,seed,d))
        for i,method in enumerate(METHODS[2:]):
            d={k:np.concatenate([b[i][k] for b in batch]) for k in batch[0][i]}
            checks.append(ratios(sp,method,'pooled',d))
    table(REPORT/'k6.csv',checks)
    table(REPORT/'executed.csv',rows)
    store(REPORT/'supplement.json',{f:sha(REPORT/f) for f in ('k6.csv','executed.csv')})

if __name__=='__main__':main()
