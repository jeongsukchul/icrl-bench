"""Exploratory FM contrasts. Reuse the paired resampling scheme, no new decision rules."""
import numpy as np
from budget_spec import COUNTS, SMALL, SEEDS, SPLITS, SOURCES, ID, read, out, name
from budget_report import paired_bootstrap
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
        for label,x in [('2·4·8',low),('32·64',high),('small budget − large budget',low-high)]:
            pairs[(sp,m,label)]=x
tab=table('Distribution|Target versus FM|Number of candidates|FM − target ΔReturn|98.75% interval|ΔMean Cost|ΔViolation %p|Violation interval %p|Positive seeds|ΔReturn by seed')
for (sp,m,n),(v,b) in paired_bootstrap(pairs).items():
    lo,hi=np.quantile(b,[.00625,.99375],axis=0)
    r,_,c,w=v.mean(0)
    tab.append(row(sp,m,n,r,f'[{lo[0]:+.4f}, {hi[0]:+.4f}]',c,w,f'[{lo[3]:+.4f}, {hi[3]:+.4f}]',
                   int((v[:,0]>0).sum()),', '.join(f'{x:+.4f}' for x in v[:,0])))
(d/'secondary.md').write_text('\n'.join(['# E157 · Differences between FM and each control by budget','','A post-hoc descriptive analysis. The same maps as E156 were used. These are results selected among several comparisons and are not used for any further confirmatory verdict. Each interval uses 8000 resamples, keeping the pairing of the 9 seeds and 256 maps.','',*tab])+'\n')
