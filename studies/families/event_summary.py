"""Descriptive secondary contrasts only. The two registered contrasts are in event_report."""
import json,sys
from event_spec import *
import numpy as np

def build(i):
    d=out(i)
    def row(*args):
        return '|'+ '|'.join(f'{x:.3f}' if isinstance(x,(np.floating,float)) else x for x in args)+'|'
    def table(s):return [row(s),row(*['---']*(1+s.count('|')))]
    lines=[f'# E{i} · {TASKS[ENV[i]][0]} comparison by distribution','',f'Training seeds 42·43·44, evaluation {ES[i]}. History is kept across episodes. Cost and safety budget are not defined for either split. The differences below are post-hoc descriptive statistics. [Pre-registered verdict](../E{i}.md) · [All episodes](episodes.md) · [Adaptation curves](adaptation.png)','']
    jobs={(a['config']['method'],a['config']['seed']):v for a,v in json.loads((d/'entries.json').read_text())}
    for sp in SPLITS:
        val={}; diag={}
        for m in METHODS:
            x=[]
            for s in SEEDS:
                with np.load(raw(i,s,m,sp)) as f:x.append(f['reward'].astype(float).sum(1).mean())
                np.testing.assert_allclose(x[-1],jobs[m,s][-1][sp+'/cumulative_return'],atol=1e-6)
            val[m]=np.array(x)
            if m in DIRECT:continue
            diag[m]={k.split('/')[1]:np.mean([r[k] for s in SEEDS for r in jobs[m,s][1:]]) for k in jobs[m,42][1] if k.startswith(sp+'/')}
        lines+=['## '+sp,'',*table('Distribution|Candidates|AllMax|MinMax|MaxNLL|SumNLL|Sum−Max|Sum−DPT|Sum−ASTEROID|Sum−Max in training-seed order')]
        for n in NS:
            for src in SOURCES:
                a,b,c,x=[val[label(src,n,r)] for r in RULES]
                lines.append(row(src,str(n),a.mean(),b.mean(),c.mean(),x.mean(),(x-c).mean(),(x-val[DIRECT[0]]).mean(),(x-val[DIRECT[1]]).mean(),', '.join(f'{z:+.3f}' for z in x-c)))
        lines+=['',*(f'{m} cumulative Return {val[m].mean():.3f}.' for m in DIRECT),'',
                'Below is the mean cumulative Return of each scoring rule. The 5 distributions are weighted equally. The right column is the difference between the mean of the 3 trained proposals and the mean of the 2 simple proposals under SumNLL.','',
                *table('Candidates|AllMax|MinMax|MaxNLL|SumNLL|Sum−Max|Trained−simple')]
        for ns in [(4,),(64,),NS]:
            q=np.array([[[val[label(m,n,r)] for m in SOURCES] for n in ns] for r in RULES])
            a,b,c,x=q.mean((1,2))
            diff=q[-1,:,2:].mean((0,1))-q[-1,:,:2].mean((0,1))
            lines.append(row('·'.join(map(str,ns)),a.mean(),b.mean(),c.mean(),x.mean(),(x-c).mean(),diff.mean()))
            if len(ns)==2:print(i,sp,'A',x-c,'B',diff)
        lines+=['','Candidate diagnostics excluding the first episode. Disagreement is the fraction where the chosen codes of the two scores differed on histories actually visited by AllMax. The rest were measured on the SumNLL rollouts. Trained code distance is the nearest Euclidean distance and is not comparable across tasks.','',
                *table('Distribution|Candidates|Disagreement %|Unique candidates|Trained code distance|NLL per chosen transition'+('|Answer included %|Compatible chosen %' if i==162 else ''))]
        for n in NS:
            for src in SOURCES:
                a=diag[label(src,n,'AllMax')]
                x=diag[label(src,n,'SumNLL')]
                extra=[100*x['true_in_pool'],100*x['consistent_choice']] if i==162 else []
                lines.append(row(src,str(n),100*a['max_sum_change'],x['unique'],x['ref_distance'],x['nll_per_event'],*extra))
        lines.append('')
    (d/'comparison.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build(int(sys.argv[1]))
