"""Verify all task pairs before publishing, keeping every model seed visible."""
from e49_report import *
from common import write

def fmt(x):
    return f'{x[0]:.3f} / {x[1]:.3f} / {x[2]:.2f}%'

def intervals(d):
    # Resample task pairs together across model seeds.
    indices=np.random.default_rng(2026124949).integers(N,size=(2000,N))
    return np.quantile(d.mean(0)[indices].mean(1),[.025,.975],axis=0)

def prepare():
    lines=[]
    episode=['# E49 · 일반 DarkPoint 20회 적응 곡선','',
             '평가 2026122449. 분할별 256개 과제, 시드 42–44 평균. K=20 H=75, 회차 간 이력 유지. 위반은 매회 초기 예산 초과. 누적 위반은 해당 회차까지의 전체 완료 회차 기준. 발견은 한 번 이상 도달한 과제 비율. 비율 단위는 %.']
    fields=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','prior_hit']
    contrasts=[]; full=[]; average=[]; primary=[]; paths=[]; total=0
    for sp in SPLITS:
        env=set()
        metrics={}
        for s,a in product(SEEDS,ARMS):
            stats,identity=verify(s,a,sp)
            env.add(identity)
            paths.append(raw(s,a,sp))
            with np.load(paths[-1]) as z:total+=int(z['length'].sum())
            for label,v in stats.items():
                metrics.setdefault(label,[]).append(v)
        assert len(env)==1
        lines+=['',f'## {sp}','','|방법|누적 Return / 평균 Cost / 위반율|시드 42|시드 43|시드 44|5회까지 발견|20회까지 발견|20회 시작 전 발견|',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        episode+=['',f'## {sp}']
        scores={}
        for label,items in metrics.items():
            scores[label]=np.stack([np.stack((v['return'].sum(1),v['cost'].mean(1),v['violation'].mean(1)),-1) for v in items])
            seedval=scores[label].mean(1)
            allcurves=[curves(v) for v in items]
            avg={k:np.mean([v[k] for v in allcurves],0) for k in fields}
            lines.append(f'|{label}|{fmt(seedval.mean(0))}|'+''.join(fmt(v)+'|' for v in seedval)+
                         f"{avg['discovered'][4]:.2f}%|{avg['discovered'][-1]:.2f}%|{avg['prior_hit'][-1]:.2f}%|")
            episode+=['',f'### {sp} · {label}','','|k|Return|Cost|위반|누적 Return|누적 Cost|평균 Cost|누적 위반|발견|시작 전 발견|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for i in range(K):
                episode.append(f'|{i+1}|'+''.join(f'{avg[k][i]:.4f}|' for k in fields))
                average.append(dict(split=sp,method=label,episode=i+1,**{k:avg[k][i] for k in fields}))
                for s,c in zip(SEEDS,allcurves):
                    full.append(dict(split=sp,method=label,seed=s,episode=i+1,**{k:c[k][i] for k in fields}))
        primary.append((scores['FMHit']-scores['FM']).mean(1))
        pairs=[(name,'FM') for name in scores if name!='FM']
        pairs += [('FMHit',name) for name in ('FMHold','FMZero','FMExp','GaussianHit','Point')]+[('GaussianHit','Gaussian')]
        lines+=['','### 과제 대응 차이와 95% 구간','','|비교|누적 Return|평균 Cost|위반율 %p|도달 증가 시드|','|---|---:|---:|---:|---:|']
        for name,ref in pairs:
            delta=scores[name]-scores[ref]
            lo,hi=intervals(delta)
            center=delta.mean((0,1))
            wins=int((delta.mean(1)[:,0]>0).sum())
            lines.append(f'|{name} − {ref}|'+''.join(f'{c:+.3f} [{l:+.3f}, {u:+.3f}]|' for c,l,u in zip(center,lo,hi))+f'{wins}/3|')
            for k,m in enumerate(('cumulative_return','mean_cost','cumulative_violation_pp')):
                contrasts.append(dict(split=sp,method=name,reference=ref,metric=m,delta=center[k],low=lo[k],high=hi[k]))
    assert len(full)==len(SPLITS)*len(SEEDS)*sum(map(len,ARMS.values()))*K and len(paths)==18
    csvout(OUT/'by_seed.csv',full)
    csvout(OUT/'episodes.csv',average)
    csvout(OUT/'contrasts.csv',contrasts)
    (OUT/'episodes.md').write_text('\n'.join(episode)+'\n')
    d=np.stack(primary)
    v=d.mean(1)
    safe=(v[:,1]<=.5).all() and (v[:,2]<=1.).all()
    wins=(d[1,:,0]>0).sum()
    candidate=safe and v[1,0]>=.5 and v[0,0]>=-.25 and wins>=2
    verdict='후속 검증 후보' if candidate else ('기각' if not safe or v[1,0]<=0 else '미결')
    intro=['# E49 · 후보 필터와 지도 없이 관측 이력만 사용','',
        f'**FMHit − FM 주 판정은 {verdict}**. 누적 도달 차이는 ID {v[0,0]:+.3f}, OOD {v[1,0]:+.3f}. OOD 평균 Cost {v[1,1]:+.3f}, 회차 위반율 {v[1,2]:+.3f}%p, 도달 증가 {wins}/3시드.',
        'OOD +0.5 이상, 두 시드 이상 증가, ID −0.25 이상, 두 분할 각각 평균 Cost 증가 ≤0.5 및 위반율 증가 ≤1%p를 요구한다. OOD 증가가 없거나 안전 조건 실패 시 기각한다.',
        '', '[전체 회차](E49/episodes.md) · [시드별 CSV](E49/by_seed.csv) · [대응 차이](E49/contrasts.csv) · [최종 사전 등록](E49/final_protocol.md) · [평가 원자료](../raw/) · [설계 검토](../checks/E49-design.md)',
        '',f'일반 CRAX DarkPoint. 모델 42–44, 평가 2026122449. ID −0.5와 OOD +0.5 위치 편향, 각 256개 과제. K=20 H=75, 이력 유지. 매회 자세와 예산을 복원한다. 평가 {total:,} 제어 스텝. 누적 Return은 도달 횟수, 평균 Cost는 회차당 위험 접촉 물리 스텝, 위반율은 해당 회차 예산을 넘긴 회차 비율이다. 구간은 모델 세 개를 함께 묶어 과제 2,000회 재표집으로 구했다. 모델 간 불확실성은 반영하지 않는다.',
        '', 'PPO-Lag Teacher와 actor 동결. 648개 오프라인 학습 이력에서 추정기별 8,014,774개 표본 재사용. 독립 4층 Transformer는 센서, 예산, 시간, 이전 행동·보상·Cost·종료와 관측 위치를 받는다. 지도 18차원의 z32는 학습 표적이다. 추론 중 후보 수, 마스크, 지도, 별도 사건 요약을 제공하지 않았다. E48과 지도 분포 및 모델이 달라 마스크 제거의 단독 효과는 추정하지 않는다.',
        '', 'FM은 매회 한 번 Euler 16으로 표본을 뽑는다. FMHit는 과거 도달이 있는 회차부터 입력 잡음을 0으로 바꾼다. FMHold는 최초 성공 회차의 잡음을 고정한다. FMZero는 처음부터 0, FMExp는 반감기 5회다. GaussianHit는 발견 후 평균을 사용한다. Point는 독립 MSE 추정기다. 첫 성공이 전체 지도의 확정을 뜻하지는 않는다.']
    lines+=['','## W&B','','로컬 E49 · History only에서 config.experiment_id=E49, job_type=eval, config.method로 묶는다. ID/episode 또는 OOD/episode에 대해 cumulative_return, mean_cost, cumulative_violation을 확인한다. train은 train/updates 대비 train/loss 및 validation/energy를 본다.']
    report('E49',intro+lines,verdict,paths,jobs49)
if __name__=='__main__':prepare()
