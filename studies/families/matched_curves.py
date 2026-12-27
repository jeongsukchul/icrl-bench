"""Aggregate fork curves across seeds without joining independent outcomes."""
from matched_report import *
def curves():
    items=json.loads((D/'entries.json').read_text())
    rows={(m['config']['method'],m['config']['seed']):r for m,r in items if m['job_type']=='eval'}
    cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')
    lines=[f'# E{E} · Results of forking one episode from the same failure history','',
           f'Seeds 42~50, evaluation {ES}, 256 maps each for ID and OOD, K20 H75. The first episode has an empty history, and afterwards only fork results of maps with no success so far are shown. This is not a rollout connecting different k. Cumulative values combine only the original failure history and that fork. In later episodes the remaining maps differ. Seeds weighted equally; where the name has no estimator it is the mean of the three probabilistic estimators.','']
    for sp in SPLITS:
        lines+=['## '+sp,'',*table('Method|k|Map·seed pairs|Fork Return|Cost|Episode violation %|Cumulative Return including prefix|Cumulative Cost|Mean Cost|Cumulative episode violation %')]
        for m in ('Target','Matched','Base',*DIRECT,*(a for a,s in rows if s==42 and a not in DIRECT)):
            names=[m+h for h in HEAD] if m in ARMS else [m]
            for t in range(20):
                n=sum(rows[names[0],s][t][sp+'/n'] for s in SEEDS)
                vals=np.mean([[rows[a,s][t][sp+'/'+f] for f in cols] for s in SEEDS for a in names],0)
                lines.append(row(m,t+1,n,*vals))
        lines+=['']
    (D/'curves.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':curves()
