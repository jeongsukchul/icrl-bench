"""Exploratory paired cross-context error on saved first-success action predictions."""
from decoder_spec import *
import numpy as np
def paired(y,a):
    # Same queries and draw index. Each successful world appears once on each side.
    i=np.random.default_rng(ES).permutation(len(y))
    j=np.roll(i,-1)
    target=y[i]-y[j]
    error=(a[i]-a[j])-target[:,None]
    return np.mean(abs(target)),np.mean(abs(error))
def build():
    lines=['# Decoding the action difference between two worlds at the first success episode','',
           'Post hoc analysis. MAE between the Teacher action difference and the decoded action difference of two worlds on the same evaluation queries. The successful worlds were shuffled once with the evaluation seed and paired cyclically with the next world. History samples with the same index are used on both sides. Within the same task·seed·history source, all comparison arms used the same pairs. The pairs are not independent, and undiscovered worlds were excluded. Per-sample errors and ground-truth code errors are shown together.','',
           '|Task|Split|History|Estimator|Representation|Teacher difference magnitude|Ground-truth code Δ error|History Δ error|42|43|44|','|'+'---|'*11]
    for e,sp,h in itertools.product(TASK,SPLITS,HEADS):
        ref={}
        for v in CASES:
            values={src:[] for src in SOURCES}
            for s in SEEDS:
                with np.load(raw(E,s,name(e,v,h),sp)) as f:
                    for src in SOURCES:
                        ix=f[src+'_index']
                        if not len(ix):
                            values[src].append([np.nan]*3)
                            continue
                        y=f['teacher'][ix]
                        a=f[src+'_actions']
                        true=f['true_action'][ix,None]
                        scale,err=paired(y,a)
                        _,oracle=paired(y,true)
                        assert ref.setdefault((s,src),scale)==scale
                        values[src].append([scale,oracle,err])
            for src,x in values.items():
                x=np.array(x)
                row=np.r_[np.nanmean(x,axis=0),x[:,-1]]
                lines.append(f'|{TASK[e]}|{sp}|{src}|{h}|{v}|'+
                             '|'.join(f'{a:.4f}' if np.isfinite(a) else '—' for a in row)+'|')
    (D/'relation.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
