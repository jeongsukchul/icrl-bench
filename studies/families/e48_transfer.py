"""Descriptive decomposition by the FM trigger; verify the registered switches."""
from e48_summary import *
def main():
    lines=['# E48 · Intervention when there is a single candidate','',
           'The baseline FM and Switch, Zero, Recode use the same samples and actions while multiple candidates remain up to the episode start. After confirmation the candidates do not grow again. So the three switches start at the same point. In each row Return is the per-episode success rate. The denominator of the effect is the number of episodes included in that row.','']
    rows=[]
    for sp in SPLITS:
        lines+=['## '+sp,'','|Episode start|Method|Episodes|Success rate|Mean Cost|Violation rate|','|---|---|---:|---:|---:|---:|']
        known=np.stack([values('FM',s,sp)['known_start'] for s in SEEDS])>0
        for state,cond in [('multiple',~known),('confirmed',known)]:
            for m in ('FM','Zero','Switch','Recode'):
                y={k:np.stack([values(m,s,sp)[k] for s in SEEDS]) for k in ('return','cost','violation','known_start')}
                np.testing.assert_array_equal(known,y['known_start']>0)
                r,c,v=[y[k][cond].mean() for k in ('return','cost','violation')]
                lines.append(f'|{state}|{m}|{cond.sum():,}|{r*100:.2f}%|{c:.3f}|{v:.2f}%|')
        lines+=['','### Cumulative comparison up to episodes 1, 5, 10, 20','',
                'Each cell is cumulative Return / mean Cost / episode violation rate.','',
                '|Method|1|5|10|20|','|---|---:|---:|---:|---:|']
        for m in MODES:
            q=prefix(m,sp)
            lines.append('|'+m+'|'+''.join(fmt([q[key][i] for key in ('cumulative_return','mean_cost','cumulative_violation')])+'|' for i in [0,4,9,19]))
        lines+=['','### Per-seed difference vs FM','',
                'Cumulative Return difference / mean Cost difference / episode violation rate difference (%p)','',
                '|Method|42|43|44|','|---|---:|---:|---:|']
        for m in MODES:
            d=(summary(m,sp)-summary('FM',sp)).mean((1,2))
            lines.append('|'+m+'|'+''.join(f'{r:+.3f} / {c:+.3f} / {v:+.2f}|' for r,c,v in d))
            for i,s in enumerate(SEEDS):
                rows.append(dict(split=sp,method=m,seed=s,delta_return=d[i,0],delta_mean_cost=d[i,1],delta_violation_pp=d[i,2]))
        lines.append('')
    csvout(O/'seed_deltas.csv',rows)
    (O/'transfer.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
