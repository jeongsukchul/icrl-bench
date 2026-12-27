"""Descriptive decomposition and matched discovery timing, no policy interventions."""
from count_spec import ID,COUNTS,SOURCES,SEEDS,SPLITS,name,out,read
from matched_report import row,table
import numpy as np

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
tab=table('Split|Method|N|First success fraction|Cumulative later successes|Cumulative Return|Mean Cost|Violation %|Opportunities after discovery|Success after discovery %')
pairs=table('Split|N|Comparison|Map·seed pairs|Later episodes|FM later-episode Return|Mean Cost|Violation %|Control later-episode Return|Mean Cost|Violation %')
for sp in SPLITS:
    for n in COUNTS:
        a={m:np.concatenate([u[sp+name(m,n)] for u in data]) for m in SOURCES}
        first={}
        for m,b in a.items():
            r=b[...,0]
            first[m]=np.where(r.any(1),r.argmax(1),20)
            hit=(first[m]<20).mean()
            post=np.arange(20)[None,:]>first[m][:,None]
            more=(post*r).sum(1).mean()
            np.testing.assert_allclose(hit+more,r.sum(1).mean())
            tab.append(row(sp,m,n,hit,more,hit+more,b[...,1].mean(),b[...,2].mean(),post.sum(1).mean(),100*r[post].mean()))
        for m in SOURCES[:-1]:
            eq=(first[m]==first['FM']) & (first[m]<19)
            take=eq[:,None]&(np.arange(20)[None,:]>first[m][:,None])
            pairs.append(row(sp,n,'FM − '+m,eq.sum(),take.sum(),*a['FM'][take,:3].mean(0),*a[m][take,:3].mean(0)))
(d/'reuse.md').write_text('\n'.join([f'# E{ID} · First success and later successes','','This is a post hoc diagnostic. The reward up to the first success equals whether success occurred, and the remaining cumulative reward is the number of later successes. Opportunities after discovery include non-discovery as 0.','',*tab,'','## Cases matching up to the first success episode on the same map·seed','','Only the later episodes of pairs whose first success is within episode 19 were summed. The paths experienced differ by policy and the sample is selected on outcomes, so no causal effect is estimated.','',*pairs])+'\n')
