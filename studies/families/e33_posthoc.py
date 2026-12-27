"""Exploratory paired comparisons after E33, no retraining."""
import numpy as np
from common import ROOT
from e33_queries import ES,D
from e33_report import P,SEEDS,csvout

def paired(sp):
    with np.load(D/(sp+'.npz')) as p:f,st=p['frames'],p['first']
    with np.load(D/'queries.npz') as queries:q,x=queries[sp+'_q'],queries[sp+'_x']
    rows=np.where((q[:,1]==19)&(q[:,7]==5))[0]
    pair=q[rows,0]
    def avg(vals):
        return np.bincount(pair,vals)/np.bincount(pair)
    retrieval=[]
    for z in rows:
        i=q[z,0]
        values=[]
        for side in (0,1):
            lane=i*2+side
            frames=f[lane,1:st[lane,19]-1]
            sel=(frames[:,27]==0)&np.isin(frames[:,28],[0,5])
            obs=frames[sel]
            idx=np.linalg.norm(obs[:,30:32]*1.5-x[z],axis=-1).argmin()
            values.append(obs[idx,28])
        retrieval.append(50+50*np.sign(q[z,6]*(values[0]-values[1])))
    print(sp,'retrieval',avg(retrieval).mean())
    metrics=[]
    for s in SEEDS:
        with np.load(ROOT/f'raw/E33-{s}.npz') as raw:
            val=[np.array([avg(50+50*np.sign(d[rows])) for d in raw[sp+'_'+m]]) for m in ('F','G')]
            metrics.append(val[0]-val[1])
            labels=raw['names']
    delta=np.stack(metrics)
    weights=np.random.default_rng(ES).multinomial(128,[1/128]*128,size=5000)/128
    for lab,a in zip(labels,delta.transpose(1,0,2)):
        lo,hi=np.quantile(weights@a.mean(0),[.025,.975])
        if lab in ('joint','map','h'):print(sp,lab,a.mean(),lo,hi)
        yield dict(split=sp,metric=lab,FM_minus_Gaussian_pp=a.mean(),lo=lo,hi=hi,history_lookup_pct=avg(retrieval).mean())
csvout(P/'exploratory.csv',[r for sp in ('ID','OOD') for r in paired(sp)])
