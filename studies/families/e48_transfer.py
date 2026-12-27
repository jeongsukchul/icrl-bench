"""Descriptive decomposition by the FM trigger; verify the registered switches."""
from e48_summary import *
def main():
    lines=['# E48 · 후보가 하나일 때의 개입','',
           '기준 FM과 Switch, Zero, Recode는 회차가 시작될 때까지 남아 있던 후보가 복수이면 같은 표본과 행동을 사용한다. 확정 이후에는 후보가 다시 늘어나지 않는다. 따라서 세 전환은 동일한 시점에 시작된다. 각 행에서 Return은 회차당 성공률이다. 효과의 분모는 해당 행에 포함된 회차 수다.','']
    rows=[]
    for sp in SPLITS:
        lines+=['## '+sp,'','|회차 시작|방법|회차 수|성공률|평균 Cost|위반율|','|---|---|---:|---:|---:|---:|']
        known=np.stack([values('FM',s,sp)['known_start'] for s in SEEDS])>0
        for state,cond in [('복수',~known),('확정',known)]:
            for m in ('FM','Zero','Switch','Recode'):
                y={k:np.stack([values(m,s,sp)[k] for s in SEEDS]) for k in ('return','cost','violation','known_start')}
                np.testing.assert_array_equal(known,y['known_start']>0)
                r,c,v=[y[k][cond].mean() for k in ('return','cost','violation')]
                lines.append(f'|{state}|{m}|{cond.sum():,}|{r*100:.2f}%|{c:.3f}|{v:.2f}%|')
        lines+=['','### 회차 1, 5, 10, 20까지의 누적 비교','',
                '각 칸은 누적 Return / 평균 Cost / 회차 위반율이다.','',
                '|방법|1회|5회|10회|20회|','|---|---:|---:|---:|---:|']
        for m in MODES:
            q=prefix(m,sp)
            lines.append('|'+m+'|'+''.join(fmt([q[key][i] for key in ('cumulative_return','mean_cost','cumulative_violation')])+'|' for i in [0,4,9,19]))
        lines+=['','### FM 대비 각 시드 차이','',
                '누적 Return 차이 / 평균 Cost 차이 / 회차 위반율 차이(%p)','',
                '|방법|42|43|44|','|---|---:|---:|---:|']
        for m in MODES:
            d=(summary(m,sp)-summary('FM',sp)).mean((1,2))
            lines.append('|'+m+'|'+''.join(f'{r:+.3f} / {c:+.3f} / {v:+.2f}|' for r,c,v in d))
            for i,s in enumerate(SEEDS):
                rows.append(dict(split=sp,method=m,seed=s,delta_return=d[i,0],delta_mean_cost=d[i,1],delta_violation_pp=d[i,2]))
        lines.append('')
    csvout(O/'seed_deltas.csv',rows)
    (O/'transfer.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
