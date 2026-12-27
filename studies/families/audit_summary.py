"""Descriptive counts and rankings from paired comparisons, with split-specific results."""
from audit_cross_task import D, f
import pandas as pd

def summary():
    a=pd.read_csv(D/'scores.csv')
    r=pd.read_csv(D/'ranks.csv')
    b=pd.read_csv(D/'deltas.csv')
    assert a.id.nunique()==11 and len(b)>2500
    rows=['# Consistency and rank changes by contrast','',
          '[Interpretation](README.md) · [Metrics for all methods](evidence.md) · [Episode comparison](viewer.html)','',
          'The comparable range is summarized without changing any verdict. The cumulative Return difference of two paired methods in the same setting is used. Mean win counts include small differences. Since settings of the same family are included, rows cannot be read as statistical tests of independent trials. A seed sweep win means all three seeds positive, a sweep loss all negative. The interval columns name the settings where the 95% range from crossed resampling of paired seeds and worlds excludes 0. Before multiple-comparison correction.']
    pairs=[('ASTEROIDFull','DPTFull')]
    pairs.extend((m+'Full',m+'Short') for m in ['DPT','ASTEROID','Point','Gaussian1','FM1','HT'])
    pairs.extend([('FM1Full','PointFull'),('Gaussian1Full','PointFull'),('FM1Full','Gaussian1Full'),('FM8Full','Gaussian8Full'),('FMStudent','FM1Full')])
    for m in ['FM','Gaussian']:
        pairs.extend([(m+'8Full',m+'1Full'),(m+'1FullHold',m+'1Full'),(m+'1FullZ',m+'1Full')])
    for n in ['BC','Adapt','Visit','Est']:
        pairs.extend([(n+'FM',n+'Gaussian'),(n+'FM',n+'Point'),(n+'Gaussian',n+'Point')])
    for A,B in [('Adapt','BC'),('Visit','Adapt'),('Est','Visit'),('Est','Adapt')]:
        pairs.extend((A+m,B+m) for m in ['Point','Gaussian','FM'])
    for sp in ['OOD','ID']:
        rows.extend(['','## '+sp,'','|A − B|Settings|Mean win/tie/loss|Seed sweep win/loss|Interval positive|Interval negative|','|---|---:|---:|---:|---|---|'])
        for A,B in pairs:
            x=b[(b.split==sp)&(b.A==A)&(b.B==B)]
            if x.empty:continue
            sign=[(x.delta>0).sum(),(x.delta==0).sum(),(x.delta<0).sum()]
            pos=', '.join(x.task[x.crossLo>0]) or '—'
            neg=', '.join(x.task[x.crossHi<0]) or '—'
            rows.append(f"|{A} − {B}|{len(x)}|{'/'.join(map(str,sign))}|{sum(x.wins==3)}/{sum(x[['s42','s43','s44']].max(axis=1)<0)}|{pos}|{neg}|")
        rows.extend(['','### Return rank 1 within the common 18 rows','',
             'The best mean score is cumulative Return / mean Cost / episode violation rate for safety tasks and cumulative Return / episode success rate otherwise. The last column is the mean rank correlation computed for each pair of training seeds. Even if rank 1 is the same, the ranks below it can change.','',
             '|Setting|Mean rank 1|Score|42|43|44|Mean rank 1 kept when one seed is left out|Rank correlation|','|---|---|---:|---|---|---|---:|---:|'])
        for v in r[(r.split==sp)&(r.panel=='18')].itertuples():
            t=a[(a.seed=='mean')&(a.task==v.task)&(a.split==sp)&(a.method==v.winner)].iloc[0]
            score=f'{t.R:.3f} / '+(f'{t.C:.3f} / {t.V:.2f}%' if pd.notna(t.C) else f'{t.S:.2f}%')
            rows.append(f'|{v.task}|{v.winner}|{score}|{v.s42}|{v.s43}|{v.s44}|{v.leave_one_out}/3|{v.rank_corr:.2f}|')
    (D/'overview.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':summary()
