"""One row per budget, each enclosed cell has cumulative R / mean C / violation."""
import sys
import numpy as np
from count_spec import out,read,COUNTS,SOURCES,SMALL,SPLITS,DIRECT,name
from matched_report import table,row

def triple(x):
    return f'{x[0]:.3f} / {x[2]:.4f} / {x[3]:.2f}%'

def build(ids):
    lines=['# AllMax candidate count comparison','',
    'Each cell is **20-episode cumulative Return / mean Cost / episode violation rate**. All methods share 256 maps each within the same task and evaluation seed. K=20, H=75, history kept between episodes, budget restored every episode. N=1 has no selection, and 2·4·8 is the equally weighted mean of the three conditions. DPT and ASTEROID have no N.','',
    'HiddenRoute E157 and E158 changed the evaluation maps and random numbers with the same weights and training seeds 42~50. DarkPoint uses only the common training seeds 42~44 and its own event scorer. The 3-seed contrast is a descriptive statistic restricted to the matching indices. Tasks with different maps and reward·cost scales are not summed.','']
    for sp in SPLITS:
        lines.extend(['## '+sp,''])
        for i in ids:
            e='E'+str(i)
            path=out(i)
            task='DarkPoint' if i==159 else 'HiddenRoute'
            test={157:2026123156,158:2026123158,159:2026123159}[i]
            lines.extend([f'### {e} · {task} · {test}','',
             f'[Verdict](../{e}.md) · [By episode](../{e}/curves.md) · [All episodes by seed](../{e}/episodes.md) · [Differences by distribution](../{e}/secondary.md)',''])
            base=[]
            for s in range(42,45 if i==159 else 51):
                f=read(path/f's{s}/metrics.npz')
                base.append({k:v[:,-1,3:].mean(0) for k,v in f.items() if k.startswith(sp) and v.ndim==3 and v.shape[-1]==7})
            def score(m,n,cap=9):return np.mean([v[sp+name(m,n)] for v in base[:cap]],0)
            lines+=table('N|'+'|'.join(SOURCES))
            for n in COUNTS:lines.append(row(n,*[triple(score(m,n)) for m in SOURCES]))
            for cap,label in [(9,'2·4·8'),(3,'2·4·8 (42~44)')]:
                if i==159 and cap==3:continue
                lines.append(row(label,*[triple(np.mean([score(m,n,cap) for n in SMALL],0)) for m in SOURCES]))
            lines+=['',' · '.join(m+' '+triple(score(m,0)) for m in DIRECT),'']
    (out(ids[-1])/'comparison.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':build([157,158]+([159] if 'dark' in sys.argv else []))
