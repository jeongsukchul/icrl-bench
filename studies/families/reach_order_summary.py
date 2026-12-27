"""Descriptive comparison across independently generated goal sequences."""
from prefix_spec import raw,out,SEEDS,SPLITS,digest
from usage_spec import src,methods
import numpy as np
import json
def build():
    lines=['# Sequential Reacher 4·5·10-goal comparison','',
           'All use seeds 42·43·44, 256 goal sequences each for ID·OOD, K3 H300, public history kept. Cost·violation rate undefined. Evaluation: 4 goals 2026122519, 5 goals 2026122518, 10 goals 2026122513. The outer ring is labeled OOD. Each goal count was drawn·trained separately, so the results are not interpreted as an experiment that changes only the length of the same world. The input size, completion difficulty and time left after completion also change with the number of goals.',
           '[4 goals, all episodes](episodes.md) · [5 goals, all episodes](../E118/episodes.md) · [10 goals, all episodes](../E117/episodes.md)','',
           'Current, Shift, All, Full are equally weighted means of the performance per Point·Gaussian·FM. The sample mean was not used at execution.','',
           '|Split|Goals|Method|Cumulative Return|Mean goals reached|Episode completion %|Reached in episode 1|Reached in episode 2|Reached in episode 3|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        for n,e in ((4,119),(5,118),(10,117)):
            files=json.loads((out(e)/'check.json').read_text())['sha256']
            values={}
            for m in methods(117):
                rows=[]
                for s in SEEDS:
                    f=raw(src(117,m) if e==117 else e,s,m,sp)
                    assert digest(f)==files[f.name]
                    with np.load(f) as d:
                        p=d['progress']
                        assert np.array_equal(p==n,d['success'])
                        rows.append([d['reward'].sum(-1).mean(),p.mean(),100*(p==n).mean(),*p.mean(0)])
                values[m]=np.mean(rows,axis=0)
            for label in ('Current','Shift','All','Full'):
                v=[values[label+k] for k in ('Point','Gaussian','FM')] if label!='Full' else [values[k] for k in ('PointFull','Gaussian1Full','FM1Full')]
                values[label]=np.mean(v,axis=0)
            for m,v in values.items():lines.append(f'|{sp}|{n}|{m}|'+''.join(f'{x:.4f}|' for x in v))
    (out(119)/'cross_n.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
