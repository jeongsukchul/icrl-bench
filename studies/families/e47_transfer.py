"""Descriptive evidence distinguishing control losses from observed teacher-student gaps."""
from e47_summary import *
def gaps():
    lines=['# E47 · Teacher에서 FM Student까지의 차이','',
           '실제로 정답을 준 모델이 얼마나 주행할 수 있었는지, 그 뒤에 학생이 얼마만큼 달라졌는지 구분한다. 같은 환경에서 당사자가 방문한 위치가 달라지므로 이 차이가 추정 오차의 인과적 기여도를 나타내지는 않는다.',
           '','표는 누적 Return / 회차 평균 Cost / 회차 위반율이다. 차이를 보일 때 마지막 수의 단위는 %p다. 각 분할 640과제, 시드 42–44의 평균이다. [원래 판정](../E47.md) · [모든 회차](episodes.md)']
    for sp in SPLIT:
        lines+=['',f'## {sp}','','|표현|정답 Teacher|가능 가설 균등 추출|FM Student|FM − Teacher|FM − 균등|','|---|---:|---:|---:|---:|---:|']
        for a in ARMS:
            t,q,f=[summary(a,m,sp).mean((0,1,2)) for m in ('Teacher','Exact','FM')]
            lines.append('|'+a+'|'+''.join(show(v)+'|' for v in (t,q,f,f-t,f-q)))
        lines+=['','### 무정렬 BC 대비 누적 변화','',
                '|표현|Teacher 차이|FM 차이|FM−Teacher 차이의 변화|FM 보상 우위 시드|','|---|---:|---:|---:|---:|']
        for a in ('Original','Multi','Single','Cost','Local'):
            dt=diff(a,'Teacher',sp)[0]
            ds,seed=diff(a,'FM',sp)
            lines.append('|'+a+'|'+''.join(show(v)+'|' for v in (dt,ds,ds-dt))+f"{(seed[:,0]>0).sum()}/3|")
        lines+=['','### 회차가 쌓일 때의 변화','',
                '발견은 한 번 이상 도달한 과제 비율이고, 확정은 공개 관측만으로 남은 후보가 하나인 과제 비율이다. 음성 관측으로 후보가 확정될 수 있으므로 두 비율이 다를 수 있다.',
                '', '|표현|방법|1회까지|5회까지|10회까지|20회까지|20회 발견|20회 확정|','|---|---|---:|---:|---:|---:|---:|---:|']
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
