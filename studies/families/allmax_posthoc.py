"""Exploratory diagnostic on saved evaluations, never used for candidate scoring."""
import numpy as np
from allmax_spec import ID, SOURCES, SEEDS, SPLITS, out, raw, read
from matched_report import table, row

tab=table('Split|Method|After first success|Episodes|Episode Return|Mean Cost|Violation %|Unique corridors|True corridor missing %|Adopted corridor error %|Adopted y absolute error')
for sp in SPLITS:
    for m in SOURCES:
        runs=[read(raw(ID,s,m,sp)) for s in SEEDS]
        def fetch(k):return np.concatenate([d[k] for d in runs])
        r,c,z,draws,world=map(fetch,('reward','cost','selected','draws','world'))
        g=draws[...,0]
        post=r.cumsum(1)>r
        for label,mask in [('before and at first success',~post),('after',post)]:
            stats=[r,c,100*c,1+np.count_nonzero(np.diff(np.sort(g,axis=2),axis=2),axis=2),
                   100*(g!=world[:,0,None,None]).all(2),100*(z[...,0]!=world[:,0,None]),
                   np.abs(z[...,1]-world[:,1,None])]
            tab.append(row(sp,m,label,mask.sum(),*[x[mask].mean(dtype=float) for x in stats]))
(out(ID)/'posthoc.md').write_text('\n'.join(['# E156 · Candidate composition before and after discovery (post hoc analysis)','',
    'Episodes up to the first success of each policy are separated from those after it. Maps that never succeed fall entirely in the former. Weighted by number of episodes. The actual maps were used only for diagnostics after evaluation ended. Since the discovered maps and timing differ by method, no causal effect is identified.','',*tab])+'\n')
