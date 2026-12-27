"""E47. Keep each hidden sign and episode paired within the public-map cluster."""
from e47_report import *
def panel(a,m,sp):
    return {k:np.stack([values(a,s,m,sp)[k] for s in SEEDS]) for k in ('return','cost','violation')}
@lru_cache(None)
def summary(a,m,sp):
    p=panel(a,m,sp)
    return np.stack([p['return'].sum(-1),p['cost'].mean(-1),p['violation'].mean(-1)],-1)
def prefix(a,m,sp):
    return {k:np.mean([curve(a,s,m,sp)[k] for s in SEEDS],0) for k in curve(a,42,m,sp)}
def diff(a,m,sp,ref='BC',other=None):
    d=summary(a,m,sp)-summary(ref,other or m,sp)
    return d.mean((0,1,2)),d.mean((1,2))
def boot(d):
    rng=np.random.default_rng(2026124748)
    x=d.mean((0,2)).reshape(5,32,3)
    idx=rng.integers(0,32,(2000,5,32))
    return np.quantile(x[np.arange(5)[None,:,None],idx].mean((1,2)),[.025,.975],axis=0)
def show(v):
    r,c,b=v
    return f'{r:.3f} / {c:.3f} / {b:.2f}%'
def dump():
    ref=None
    total=0
    for a,s in KEYS:
        y,b,env=load(a,s)
        if ref is None:ref=env
        assert ref==env
        total+=int(y[...,2].sum())
    return total

def episode_tables():
    lines=['# E47 · 전체 회차 적응 곡선','', '행은 모델 시드 3개의 균등 평균이다. 회차 위반은 지도별 원예산을 넘긴 회차의 비율이다. 누적 위반은 k회까지의 모든 완료 회차가 분모다. 발견은 k까지 한 번 이상 성공한 과제 비율이다. 확정은 공개 후보가 하나인 과제 비율이다.']
    rawrows=[]
    agg=[]
    for sp in SPLIT:
        lines+=['',f'## {sp}']
        for a,m in product(ARMS,MODES):
            lines+=['',f'### {sp} · {a} · {m}','','|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 위반 %|발견 %|확정 %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            d=prefix(a,m,sp)
            for i in range(20):
                row=dict(split=sp,arm=a,method=m,episode=i+1,**{k:v[i] for k,v in d.items()})
                agg.append(row)
                lines.append(f'|{i+1}|'+''.join(f'{row[k]:.4f}|' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','resolved')))
            for s in SEEDS:
                u=curve(a,s,m,sp)
                for i in range(20):
                    rawrows.append(dict(split=sp,arm=a,method=m,seed=s,episode=i+1,**{k:v[i] for k,v in u.items()}))
    write_csv('by_seed.csv',rawrows)
    write_csv('episodes.csv',agg)
    (O/'episodes.md').write_text('\n'.join(lines)+'\n')
def main():
    total=dump()
    episode_tables()
    contrasts=[]
    for sp in SPLIT:
        for a,m in product(ARMS,MODES):
            delta=summary(a,m,sp)-summary('BC',m,sp)
            low,hi=boot(delta)
            means=delta.mean((0,1,2))
            for i,metric in enumerate(['cumulative_return','mean_cost','cumulative_violation_pp']):
                contrasts.append(dict(split=sp,arm=a,method=m,baseline='BC',metric=metric,
                                      delta=means[i],lower=low[i],upper=hi[i]))
    write_csv('contrasts.csv',contrasts)
    d=np.stack([diff('Multi','FM',sp)[0] for sp in SPLIT])
    wins=np.array([(diff('Multi','FM',sp)[1][:,0]>0).sum() for sp in SPLIT])
    safe=(d[:,1]<=.5).all() and (d[:,2]<=1.).all()
    candidate=(d[:,0]>=.5).all() and (wins>=2).all() and safe
    verdict='후속 검증 후보' if candidate else '현 구성 기각' if (d[:,0]<=0).all() or not safe else '미결'
    lines=['# E47 · 행동에 맞춰 정렬한 Teacher와 Student의 주행 평가','',f'**주 판정은 {verdict}**. Multi FM과 BC FM의 대응 차이를 사전 등록했다. 두 분할 모두 누적 Return +0.5 이상, 시드 2개 이상 개선, 평균 Cost 증가 ≤0.5와 위반율 증가 ≤1%p를 요구한다. 두 분할 모두 보상 개선이 없거나 안전 한도를 넘으면 기각한다. 나머지는 미결이다.','',
           '[20회 전체 곡선](E47/episodes.md) · [시드별 CSV](E47/by_seed.csv) · [지도별 대응 차이 요약](E47/contrasts.csv) · [원자료](../raw/)','',
           '## 통제 DarkPoint','',
           f'모델 42·43·44, 새 평가 2026124701–05. 시드마다 ID·OOD 각 32지도와 목표 4방향, 분할당 160지도 640과제다. K=20, H=75, 동작당 물리 확인 최대 5번. 평가 제어 스텝 {total:,}회, 학습 0. 목표와 위험 배치를 고정하고 매회 자세와 최초 예산을 재설정한다. 관측과 양립하는 목표 방향 집합은 회차 사이 유지한다. 각 축의 목표 절댓값은 ID 0.55–0.88, OOD 0.94–1.16이다.',
           'Teacher는 정답 목표와 위험을 인코딩한다. Original은 E46에서 사용한 PPO-Lag 모델이다. BC와 나머지 네 변형은 시작 자세에서만 오프라인 증류했다. Single·Multi는 각 한 방향과 16방향에서 z를 정렬한다. Cost는 예상 비용 거리를 섞는다. Local은 관측별 actor 내부 표현을 정렬한다.',
           'Exact는 허용된 목표에서 균등하게 뽑은 하나의 가설을 인코딩한다. 세 Student는 공개 목표 절댓값, 위험 8개와 남은 마스크로 추정한다. 매회 시작 또는 후보 변화 시 한 번 갱신한다. 추정기는 하나로 확정돼도 계속 사용한다. FM Euler 16으로 단일 표본을 뽑는다. 행동은 모두 tanh 평균이다. 과거의 정답 코드 전환 및 행동 잡음 평가와 구분한다.',
           '', '각 셀은 20회 **누적 Return / 평균 Cost / 회차 위반율**이다. 도달 회차마다 1점이다. 비용은 위험 접촉 물리 스텝 수이며 위반은 회차마다 Cost가 그 지도의 예산을 초과한 경우다.']
    for i,sp in enumerate(SPLIT):
        lines+=['',f'## {sp}','','|표현|Teacher|Exact|Point|Gaussian|FM|','|---|---:|---:|---:|---:|---:|']
        for a in ARMS:
            lines.append('|'+a+'|'+''.join(show(summary(a,m,sp).mean((0,1,2)))+'|' for m in MODES))
        lines+=['','|시드|BC Teacher|Multi Teacher|BC FM|Multi FM|','|---|---:|---:|---:|---:|']
        for j,s in enumerate(SEEDS):
            lines.append(f'|{s}|'+''.join(show(summary(a,m,sp)[j].mean((0,1)))+'|' for m in ('Teacher','FM') for a in ('BC','Multi')))
        v=summary('Multi','FM',sp)-summary('BC','FM',sp)
        g=v-(summary('Multi','Teacher',sp)-summary('BC','Teacher',sp))
        lines+=['',f'Multi FM은 BC FM보다 {wins[i]}/3 시드에서 누적 Return이 높았다. 아래는 누적 Return, 평균 Cost, 회차 위반율(%p)의 차이다.']
        for name,y in [('Multi FM − BC FM',v),('Multi Teacher − BC Teacher',v-g),('Student−Teacher 간격 변화',g)]:
            lo,hi=boot(y)
            lines.append('- '+name+'　'+' / '.join(f'{q:+.3f} [{l:+.3f}, {h:+.3f}]' for q,l,h in zip(y.mean((0,1,2)),lo,hi)))
    lines+=['','평가 시드 안에서 같은 지도의 모든 방향과 세 모델 시드를 묶어 2,000회 재표집한 95% 구간이다. 학습 시드 간 변동을 포함하지 않는다. Student와 Teacher가 다른 상태를 방문하므로 간격 변화만으로 추정의 인과 효과를 주장하지 않는다.','',
            '### 로컬 W&B','',
            'E47 · Behavior rollout 그룹에서 config.estimator로 Teacher, Exact, Point, Gaussian, FM을 고르고 config.representation별로 묶는다. ID/episode와 OOD/episode를 각각 가로축으로 지정한다. 세로축 cumulative_return, mean_cost, cumulative_violation은 각 분할 접두사를 붙인다.']
    print('verdict',verdict,'wins',wins,d)
    report('E47',lines,verdict,[raw(*k) for k in KEYS],jobs47)
if __name__=='__main__':main()
