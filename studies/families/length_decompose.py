"""Descriptive, post-hoc timing breakdown for E173. No refitting or task selection."""
import numpy as np
from length_spec import *

def decompose():
    d=out(173)
    verify=json.loads((d/'check.json').read_text())['sha256']
    lines=['# E173 first discovery and later loss · post-hoc analysis', '',
           'For each task, the number of opportunities remaining from the first successful episode to the end is counted. It is 0 if there is never a success. Opportunities minus failures after the first success is the cumulative Return. Computed per task, with the three training seeds and maps weighted equally. The composition of discovered tasks differs, so this cannot be read as an intervention effect.',
           'Training 42·43·44, evaluation 2026123573. 256 per split, K20, H=L. History kept across episodes, budget 0 every episode. [All episodes](episodes.md) · [Primary verdict](../E173.md)', '',
           '|Split|L|Method|Cumulative Return|Mean Cost|Violation rate %|Discovered within 5 %|Discovered within 20 %|Opportunities|Failures after discovery|','|---'*10+'|']
    for sp in SPLITS:
        for l in sorted(LENS):
            for m in (*ARMS,*LAST):
                values=[]
                for s in SEEDS:
                    path=raw(173,s,f'L{l:02d}'+m,sp)
                    assert digest(path)==verify[path.name]
                    with np.load(path) as f:
                        r=f['reward']
                        c=f['cost']
                        known=r.cumsum(1)>0
                        chance=known.sum(1)
                        missed=(known & (r==0)).sum(1)
                        np.testing.assert_array_equal(chance-missed,r.sum(1))
                        values.append([r.sum(1).mean(),c.mean(),100*(c>f['budget'][:,None]).mean(),
                                       100*known[:,4].mean(),100*known[:,-1].mean(),chance.mean(),missed.mean()])
                lines.append(f'|{sp}|{l}|{m}|'+ '|'.join(f'{a:.4f}' for a in np.mean(values,axis=0))+'|')
    (d/'discovery.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':decompose()
