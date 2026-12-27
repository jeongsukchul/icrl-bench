"""Independent arithmetic check for E210 and compact source-by-estimator comparisons."""
import numpy as np
from lake_replay import source,read
from parity_spec import *

def compare():
    d=out(210)
    lines=['# E210 · Before/after comparison of the training-history change on the same maps','',
           'Difference between E190 and E210 of the same seed. Reaching the goal in an episode scores 1 point. There are no Cost or violation criteria. '
           'Discovery rate is the fraction of maps succeeding at least once in 10 episodes. Repeat successes is the mean over all maps of per-map cumulative Return minus the first success. '
           'The same evaluation maps were reused across the 3 training seeds.','','[Verdict](../E210.md) · [Per episode](episodes.md) · [Paired intervals](contrasts.md)','']
    for s in SEEDS:source(s)
    for sp in splits(210):
        lines+=[f'## {sp}','','|Method|Existing R|Shared R|ΔR|Per-seed ΔR (42,43,44)|Cost|Violation rate|Existing discovery rate|Shared discovery rate|Existing repeat successes|Shared repeat successes|',
                '|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|']
        allr={}
        for m in METHODS:
            for e in ([190,210] if m in METHODS[2:] else [190]):
                values=[]
                for s in SEEDS:
                    with np.load(raw(e,s,m,sp)) as f:
                        assert np.array_equal(f['reward'],f['success']) and f['reward'].shape==(64,10)
                        values.append(f['reward'].sum(1))
                allr[e,m]=np.array(values,dtype=float)
            old=allr[190,m]
            new=allr.get((210,m))
            if new is None:
                lines.append(f'|{m} E190|{old.mean():.4f}|—|—|—|—|—|{(old>0).mean():.2%}|—|{np.maximum(old-1,0).mean():.4f}|—|')
            else:
                delta=new-old
                each=', '.join(f'{x:+.4f}' for x in delta.mean(1))
                lines.append(f'|{m}|{old.mean():.4f}|{new.mean():.4f}|{delta.mean():+.4f}|{each}|—|—|{(old>0).mean():.2%}|{(new>0).mean():.2%}|{np.maximum(old-1,0).mean():.4f}|{np.maximum(new-1,0).mean():.4f}|')
        contrast=np.mean([allr[210,m] for m in METHODS[3:]],0)-allr[210,'Point']
        delta=contrast.mean()
        lo,hi=np.quantile(np.random.default_rng(2026124190).choice(contrast.mean(0),size=(4000,64)).mean(1),[.025,.975])
        lines+=['',f'Mean of the three distribution methods − Point {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]','']
        if (d/'contrasts.md').exists():
            assert f'|{sp}|distribution mean−Point|{delta:+.4f}|' in (d/'contrasts.md').read_text()
            assert f'[{lo:+.4f}, {hi:+.4f}]' in (d/'contrasts.md').read_text()
    (d/'comparison.md').write_text('\n'.join(lines))
if __name__=='__main__':compare()
