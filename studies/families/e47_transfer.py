"""Descriptive evidence distinguishing control losses from observed teacher-student gaps."""
from e47_summary import *
def gaps():
    lines=['# E47 · Difference from the Teacher to the FM Student','',
           'This separates how well the model actually given the answer could drive from how much the Student then differed. Because the positions each one visits differ in the same environment, this difference does not represent the causal contribution of estimation error.',
           '','The table is cumulative Return / per-episode mean Cost / episode violation rate. When showing differences, the unit of the last number is %p. 640 tasks per split, mean of seeds 42–44. [Original verdict](../E47.md) · [All episodes](episodes.md)']
    for sp in SPLIT:
        lines+=['',f'## {sp}','','|Representation|True Teacher|Uniform draw of admissible hypothesis|FM Student|FM − Teacher|FM − uniform|','|---|---:|---:|---:|---:|---:|']
        for a in ARMS:
            t,q,f=[summary(a,m,sp).mean((0,1,2)) for m in ('Teacher','Exact','FM')]
            lines.append('|'+a+'|'+''.join(show(v)+'|' for v in (t,q,f,f-t,f-q)))
        lines+=['','### Cumulative change relative to unaligned BC','',
                '|Representation|Teacher diff|FM diff|Change in FM−Teacher diff|Seeds with FM reward advantage|','|---|---:|---:|---:|---:|']
        for a in ('Original','Multi','Single','Cost','Local'):
            dt=diff(a,'Teacher',sp)[0]
            ds,seed=diff(a,'FM',sp)
            lines.append('|'+a+'|'+''.join(show(v)+'|' for v in (dt,ds,ds-dt))+f"{(seed[:,0]>0).sum()}/3|")
        lines+=['','### Change as episodes accumulate','',
                'Discovered is the fraction of tasks reached at least once, and confirmed is the fraction of tasks with a single candidate remaining from public observations alone. A candidate can be confirmed by negative observations, so the two fractions can differ.',
                '', '|Representation|Method|Up to 1|Up to 5|Up to 10|Up to 20|Discovered at 20|Confirmed at 20|','|---|---|---:|---:|---:|---:|---:|---:|']
        for a,m in product(ARMS,MODES):
            v=prefix(a,m,sp)
            cells=(show([v[k][i] for k in ('cumulative_return','mean_cost','cumulative_violation')]) for i in (0,4,9,19))
            lines.append(f"|{a}|{m}|"+'|'.join(cells)+f"|{v['discovered'][-1]:.2f}%|{v['resolved'][-1]:.2f}%|")
    (O/'transfer.md').write_text('\n'.join(lines)+'\n')

def directions():
    """Exploratory sign breakdown, retaining all checkpoints and both splits."""
    with np.load(raw('Original',42)) as snapshot:
        goals=np.sign(snapshot['goals'])
        assert (goals==goals[0]).all()
        signs=[''.join('+' if x>0 else '-' for x in pair) for pair in goals[0]]
    rows=[]
    for a,m,sp in product(ARMS,MODES,SPLIT):
        for i,s in enumerate(SEEDS):
            for j,sg in enumerate(signs):
                r,c,v=summary(a,m,sp)[i,:,j].mean(0)
                rows.append(dict(split=sp,arm=a,method=m,seed=s,sign=sg,cumulative_return=r,mean_cost=c,episode_violation_pct=v))
    write_csv('directions.csv',rows)
    for sp in SPLIT:
        d=summary('Original','FM',sp)-summary('Original','Gaussian',sp)
        print(sp,'Original FM-G',d.mean((0,1,2)),d.mean((1,2)),boot(d))
        for m in ('Teacher','FM'):
            print('s44',m,signs,summary('Original',m,sp)[2].mean(0))

if __name__=='__main__':
    gaps()
    directions()
