"""Show both cost and violation intervals in the primary contrasts."""
from count_spec import ID,SEEDS,SOURCES,SPLITS,name,SMALL,read,out
from count_report import paired_bootstrap
from matched_report import table,row
import numpy as np

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
pairs={}
for sp in SPLITS:
    for m in SOURCES:
        if m=='TrainPrior':continue
        pairs[(sp,m)]=np.mean([np.stack([u[sp+name(m,n)][:,-1,3:]-
                  u[sp+name('TrainPrior',n)][:,-1,3:] for u in data]) for n in SMALL],axis=0)
tab=table('Split|Method − TrainPrior|Δcumulative Return|Interval|Δmean Cost|Interval|Δviolation %p|Interval %p')
for (sp,m),(v,b) in paired_bootstrap(pairs).items():
    lo,hi=np.quantile(b,[.00625,.99375],axis=0)
    fields=[]
    for j in [0,2,3]:
        fields.extend([v[:,j].mean(),f'[{lo[j]:+.5f}, {hi[j]:+.5f}]'])
    tab.append(row(sp,m,*fields))
(d/'safety.md').write_text('\n'.join([f'# E{ID} · Safety-baseline verdict for the equal mean of N2·4·8','','The same evaluation maps and training seeds were paired and cross-resampled. Intervals are two-sided 98.75%.','',*tab])+'\n')
