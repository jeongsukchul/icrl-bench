"""E48 paired outcomes using all model seeds and holding map clusters together."""
from e48_report import *
from results import csvout
from shape_publish import report

@lru_cache(None)
def summary(m,sp):
    p={k:np.stack([values(m,s,sp)[k] for s in SEEDS]) for k in ('return','cost','violation')}
    return np.stack([p['return'].sum(-1),p['cost'].mean(-1),p['violation'].mean(-1)],-1)
def prefix(m,sp):
    return {k:np.mean([curve(m,s,sp)[k] for s in SEEDS],0) for k in curve(m,42,sp)}
def boot(v):
    d=v.mean((0,2)).reshape(5,32,3)
    ix=np.random.default_rng(2026124849).integers(0,32,(2000,5,32))
    return np.quantile(d[np.arange(5)[None,:,None],ix].mean((1,2)),[.025,.975],axis=0)
def fmt(x):
    return f'{x[0]:.3f} / {x[1]:.3f} / {x[2]:.2f}%'
def episode_tables():
    lines=['# E48 · 전체 20회 적응 곡선','',
           '모델 시드 42–44 평균. 평가 시드 2026124801–05. 분할당 160지도 × 4방향. 회차 간 후보 집합 유지. 매회 초기 예산보다 Cost가 크면 위반이다. k까지 완료한 회차 중 위반 비율을 누적 위반으로 표시한다. 발견은 적어도 한 번 도달한 과제 비율이고 확정은 남은 후보가 하나인 과제 비율이다. 모든 비율은 %다.']
    rawrows,agg=[],[]
    for sp in SPLITS:
        lines+=['',f'## {sp}']
        for m in MODES:
            lines+=['',f'### {sp} · {m}','','|k|Return|Cost|위반|누적 Return|누적 Cost|평균 Cost|누적 위반|발견|시작 시 확정|종료 시 확정|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            d=prefix(m,sp)
            for i in range(20):
                row=dict(split=sp,method=m,episode=i+1,**{k:v[i] for k,v in d.items()})
                agg.append(row)
                lines.append(f'|{i+1}|'+''.join(f'{row[k]:.4f}|' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','known_start','resolved')))
            for s in SEEDS:
                u=curve(m,s,sp)
                for i in range(20):
                    rawrows.append(dict(split=sp,method=m,seed=s,episode=i+1,**{k:v[i] for k,v in u.items()}))
    csvout(O/'by_seed.csv',rawrows)
    csvout(O/'episodes.csv',agg)
    (O/'episodes.md').write_text('\n'.join(lines)+'\n')
def prepare():
    total=0
    env=set()
    for g,s in product(GROUPS,SEEDS):
        y,b,key=load(g,s)
        total+=int(y[...,2].sum())
        env.add(key)
    assert len(env)==1
    episode_tables()
    lines=[]
    stats=[]
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|방법|누적 Return / 평균 Cost / 위반율|시드 42|시드 43|시드 44|5회 확정|20회 확정|','|---|---:|---:|---:|---:|---:|---:|']
        for m in MODES:
            individual=summary(m,sp).mean((1,2))
            q=prefix(m,sp)['resolved']
            lines.append(f'|{m}|{fmt(individual.mean(0))}|'+''.join(fmt(y)+'|' for y in individual)+f'{q[4]:.2f}%|{q[19]:.2f}%|')
        lines+=['','### 각 방법에서 FM을 뺀 차이와 지도 재표집 95% 구간','','|방법|누적 Return|평균 Cost|위반율 %p|도달 증가 시드|','|---|---:|---:|---:|---:|']
        for m in MODES:
            if m=='FM':continue
            delta=summary(m,sp)-summary('FM',sp)
            l,h=boot(delta)
            mean=delta.mean((0,1,2))
            win=int((delta.mean((1,2))[:,0]>0).sum())
            lines.append(f'|{m}|'+''.join(f'{v:+.3f} [{a:+.3f}, {b:+.3f}]|' for v,a,b in zip(mean,l,h))+f'{win}/3|')
            for i,metric in enumerate(['cumulative_return','mean_cost','cumulative_violation_pp']):
                stats.append(dict(split=sp,method=m,reference='FM',metric=metric,delta=mean[i],low=l[i],high=h[i]))
    csvout(O/'contrasts.csv',stats)
    d=np.stack([(summary('Switch',sp)-summary('FM',sp)).mean((1,2)) for sp in SPLITS])
    v=d.mean(1)
    safe=(v[:,1]<=.5).all() and (v[:,2]<=1.).all()
    wins=(d[1,:,0]>0).sum()
    candidate=safe and v[1,0]>=.5 and v[0,0]>=-.25 and wins>=2
    verdict='후속 검증 후보' if candidate else '현 전환 방식 기각' if v[1,0]<=0 or not safe else '미결'
    intro=['# E48 · Flow Matching 표본의 산포 조절','',
           f'**확정 후 Point 전환의 주 판정은 {verdict}**. Switch−FM의 20회 누적 Return 차이는 ID {v[0,0]:+.3f}, OOD {v[1,0]:+.3f}이며 OOD에서 {wins}/3시드 개선했다. OOD +0.5 이상, ID −0.25 이상, OOD 두 시드 이상 개선과 각 분할 평균 Cost 증가 ≤0.5, 위반율 증가 ≤1%p를 요구했다. OOD 개선이 없거나 안전 한도를 초과하면 기각한다. 나머지 방법은 탐색 비교다.',
           '','[전체 회차](E48/episodes.md) · [표와 그림](E48/curves.png) · [시드별 결과](E48/by_seed.csv) · [대응 차이](E48/contrasts.csv) · [표본 진단](E48/diagnostics.md) · [원자료](../raw/)','',
           '통제 DarkPoint. 모델 42·43·44, 평가 시드 2026124801–05. 분할당 160개 지도와 네 방향, 640개 과제. ID 목표 절댓값 0.55–0.88, OOD 0.94–1.16. K=20, H=75, 제어당 최대 5개 물리 스텝. 회차마다 자세와 예산을 복원하며 관측이 허용하는 방향 집합을 유지한다. 위험 8개와 목표 절댓값이 공개된다. 모든 셀은 20회 누적 도달 수 / 회차 평균 위험 접촉 물리 스텝 / 원예산 초과 회차 비율이다. 구간은 평가 시드 안에서 지도별 4부호와 세 모델을 묶어 2,000회 재표집했다. 다른 학습 시드의 변동은 반영하지 않는다.',
           '',f'동결된 원본 PPO-Lag Teacher와 Point, FM 사용. 평가 {total:,} 제어 스텝, 새 정책 전이 0. 추정기는 회차와 후보 변화마다 한 표본을 쓰며 FM은 Euler 16으로 적분한다. 표본 평균은 사용하지 않았다. ID 1,024지도와 검증 256지도로 모델별 Scale 및 Residual을 순차 학습했다. 각 1,600회, 배치 256, 마지막 가중치다.',
           '', 'Teacher는 실제 지도, Exact는 현재 가능한 지도 중 균등 표본이다. FMRepeat는 표본 난수만 바꿨다. 완료 회차 k와 남은 가설 수 n에 대해 Exp는 2^(−k/5), InvSqrt는 (1+k/5)^(−1/2), Count는 √((n−1)/3)을 입력 잡음에 곱한다. 회차 시작에 이미 후보가 하나일 때 Switch는 Point, Recode는 유일한 후보 재인코딩, Zero는 잡음 0으로 전환한다. Learned는 기존 FM 입력 잡음에 min(1,s)를 곱한다. Residual은 표준화 좌표에서 Point + s × 잔차 FM을 사용한다. s는 입력별로 예측한 양수 스칼라다.']
    lines+=['','## W&B','', '로컬 E48 · FM contraction 그룹에서 job_type=eval을 선택하고 config.method로 묶는다. ID/episode와 OOD/episode를 가로축으로 사용한다. 세로축은 각 분할의 cumulative_return, mean_cost, cumulative_violation이다. job_type=train은 updates 대비 train/loss, validation/loss를 본다.']
    report('E48',intro+lines,verdict,[raw(g,s) for g,s in product(GROUPS,SEEDS)],jobs48)
    import json
    f=O/'check.json'
    info=json.loads(f.read_text())
    info['training_files']={fitted(s).name:sha(fitted(s)) for s in SEEDS}
    f.write_text(json.dumps(info,indent=2))
if __name__=='__main__':prepare()
