"""Exploratory FM contrasts. Reuse the paired resampling scheme, no new decision rules."""
import numpy as np
from count_spec import COUNTS, SMALL, SEEDS, SPLITS, SOURCES, ID, read, out, name
from count_report import paired_bootstrap
from matched_report import table,row

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
pairs={}
for sp in SPLITS:
    for m in SOURCES:
        if m=='FM':continue
        def diff(n):
            return np.stack([u[sp+name('FM',n)][:,-1,3:]-u[sp+name(m,n)][:,-1,3:] for u in data])
        low=np.mean([diff(n) for n in SMALL],axis=0)
        high=np.mean([diff(n) for n in (32,64)],axis=0)
        for label,x in [('4',diff(4)),('2·4·8',low),('32·64',high),('small budget − large budget',low-high)]:
            pairs[(sp,m,label)]=x
tab=table('Distribution|Target versus FM|Candidate count|FM − target ΔReturn|98.75% interval|Δmean Cost|Δviolation %p|Violation interval %p|Positive seeds|ΔReturn by seed')
for (sp,m,n),(v,b) in paired_bootstrap(pairs).items():
    lo,hi=np.quantile(b,[.00625,.99375],axis=0)
    r,_,c,w=v.mean(0)
    tab.append(row(sp,m,n,r,f'[{lo[0]:+.4f}, {hi[0]:+.4f}]',c,w,f'[{lo[3]:+.4f}, {hi[3]:+.4f}]',
                   int((v[:,0]>0).sum()),', '.join(f'{x:+.4f}' for x in v[:,0])))
(d/'secondary.md').write_text('\n'.join([f'# E{ID} · Differences between FM and each control by budget','',f'N4 of FM versus Gaussian and the change in the difference with small budgets are pre-specified secondary comparisons. The rest are descriptive statistics. Each interval used 8000 resamples and kept the pairing over {len(SEEDS)} seeds and 256 maps.','',*tab])+'\n')
