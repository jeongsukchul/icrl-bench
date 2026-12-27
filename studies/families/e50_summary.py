"""Paired endpoints on the full population and separate exposure diagnostics."""
from e50_report import *
from e49_summary import fmt

def interval(arr):
    ix=np.random.default_rng(2026125050).integers(N,size=(2000,N))
    return np.quantile(arr[ix].mean(1),[.025,.975],axis=0)

def judge(deltas,rates):
    d=deltas['Mix','OOD']
    gain=d[:,:,0].mean()
    low=interval(d[:,:,0].mean(0))[0]
    wins=int((d[:,:,0].mean(1)>0).sum())
    good=gain>=.5 and low>0 and wins>=2 and deltas['Mix','ID'][:,:,0].mean()>=-.25
    unsafe=rates is not None and any(
        deltas['Mix',sp][:,:,1].mean()>.5 or deltas['Mix',sp][:,:,2].mean()>1 or rates['Mix',sp]>.01
        for sp in SPLITS)
    return '기각' if unsafe or gain<=0 else ('통과' if good else '미결')

def prepare():
    methods=[m for arms in ARMS.values() for m in arms]
    stats,exposure,identity,match={},{},{},{}
    paths=[];diagnostics=[];full=[];means=[];contrasts=[];individual=[]
    panels=[];ep=['# E50 · K20 전 회차','',
        '모델 42–44, 평가 2026122450. ID/OOD 각 256개 지도. 이력 유지. 누적 위반은 회차별 원 예산을 넘긴 비율(%).']
    diag=[]
    for reset,sp in product(RESETS,SPLITS):
        family={m:[] for m in methods}
        for s,a in product(SEEDS,ARMS):
            v,digest,rows,prefix=verify(s,a,sp,reset)
            assert identity.setdefault(sp,digest)==digest
            assert match.setdefault((s,a,sp),prefix)==prefix
            paths.append(raw(s,a,sp,reset))
            diagnostics.extend(rows)
            for m,x in v.items():family[m].append(x)
        panels+=['',f'## {reset} · {sp}','','|방법|누적 Return / 평균 Cost / 위반율|시드 42|시드 43|시드 44|발견율|제어당 Cost|',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for m,items in family.items():
            score=np.stack([np.stack([v['return'].sum(1),v['cost'].mean(1),v['violation'].mean(1)],-1) for v in items])
            stats[reset,sp,m]=score
            cs=[curves(v) for v in items]
            avg={k:np.mean([x[k] for x in cs],0) for k in cs[0]}
            rate=sum(v['cost'].sum() for v in items)/sum(v['length'].sum() for v in items)
            exposure[reset,sp,m]=rate
            panels.append(f'|{m}|{fmt(score.mean((0,1)))}|'+''.join(fmt(x)+'|' for x in score.mean(1))+
                         f"{avg['discovered'][-1]:.2f}%|{rate:.4f}|")
            ep+=['',f'## {reset} · {sp} · {m}','','|k|Return|Cost|위반|누적 Return|누적 Cost|평균 Cost|누적 위반|발견율|평균 길이|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for i in range(K):
                keys=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','length']
                ep.append(f'|{i+1}|'+''.join(f'{avg[k][i]:.4f}|' for k in keys))
                record=dict(reset=reset,split=sp,method=m,episode=i+1)
                means.append(dict(**record,**{k:v[i] for k,v in avg.items()}))
                for seed,x in zip(SEEDS,cs):
                    full.append(dict(**record,seed=seed,**{k:v[i] for k,v in x.items()}))
            for stage in ('all','later','after_safe','after_violation'):
                subset=[d for d in diagnostics if (d['reset'],d['split'],d['method'],d['stage'])==(reset,sp,m,stage)]
                assert len(subset)==3
                def total(k):return sum(d[k] for d in subset)
                n=total('episodes')
                if n:
                    diag.append(dict(reset=reset,split=sp,method=m,stage=stage,episodes=n,
                      success_pct=100*total('reward')/n,mean_cost=total('cost')/n,violation_pct=100*total('over')/n,
                      mean_length=total('steps')/n,cost_per_control=total('cost')/total('steps'),
                      mean_head_sigma=total('sigma')/n if m.startswith('Gaussian') else '',
                      mean_later_distance_to_first_z=total('z_dist_sum')/total('post_count') if total('post_count') else ''))
    assert len(set(identity.values()))==2 and len(paths)==36 and len(full)==2640
    pairs=[('FMHold','GaussianHold'),('DID','Base')]+[(a+'Hold',a+x)
           for a in ('FM','Gaussian') for x in ('Base','Random','Z','Replay')]
    ranks=[]
    for m,ref in pairs:
        diffs={}; rates={}
        for reset,sp in product(RESETS,SPLITS):
            def get(n):return stats[reset,sp,n]
            if m=='DID':
                d=get('FMHold')-get('FMBase')-(get('GaussianHold')-get('GaussianBase'))
            else:
                d=get(m)-get(ref)
                rates[reset,sp]=exposure[reset,sp,m]-exposure[reset,sp,ref]
            diffs[reset,sp]=d
            for seed,x in zip(('all',*SEEDS),(d.mean(0),*d)):
                lo,hi=interval(x)
                row=dict(reset=reset,split=sp,method=m,reference=ref,seed=seed)
                for k,key in enumerate(('return','cost','violation_pp')):
                    row.update({key:x[:,k].mean(),key+'_low':lo[k],key+'_high':hi[k]})
                individual.append(dict(row,cost_per_control_delta=rates.get((reset,sp),"") if seed=="all" else "",wins=int((d.mean(1)[:,0]>0).sum()) if seed=="all" else ""))
                if seed=="all":
                    row.update(cost_per_control_delta=rates.get((reset,sp),''),wins=int((d.mean(1)[:,0]>0).sum()))
                    contrasts.append(row.copy())
        if m in ('DID','FMHold'):
            ranks.append(judge(diffs,None if m=='DID' else rates))
    def decision(r):
        return '기각' if '기각' in r else ('기준 충족' if all(x=='통과' for x in r) else '미결')
    verdict=decision(ranks)
    assert len(ranks)==6
    intro=['# E50 · 첫 성공의 잡음과 행동 재사용','',
      f'**Mix 공동 주 비교 {decision(ranks[:2])}. FM 전용 확대 {verdict}.**',
      'A는 FMHold − GaussianHold, B(DID)는 (FMHold − FMBase) − (GaussianHold − GaussianBase). B에도 발견 시점과 재사용 기회 차이가 남는다. 주 지표는 미발견 과제를 포함한 20회 누적 도달이다.',
      '','|Mix 대조|ID 차이 R / C / 위반%p|OOD 차이 R / C / 위반%p|OOD 도달 95% 구간|OOD 개선 시드|판정|','|---|---:|---:|---:|---:|---|']
    for (m,ref),status in zip(pairs,ranks):
        x,y=[r for r in contrasts if r['reset']=='Mix' and (r['method'],r['reference'])==(m,ref)]
        def show(r):return f"{r['return']:+.3f} / {r['cost']:+.3f} / {r['violation_pp']:+.3f}"
        label='B (DID)' if m=='DID' else m+' − '+ref
        intro.append(f"|{label}|{show(x)}|{show(y)}|[{y['return_low']:+.3f}, {y['return_high']:+.3f}]|{y['wins']}/3|{status}|")
    total=sum(d['steps'] for d in diagnostics if d['stage']=='all')
    intro+=['','누적 도달 OOD +0.5 이상, 지도 대응 95% 구간 하한 양수, 2/3시드 이상 개선 및 ID −0.25 이상. B 외에는 ID와 OOD 각각 평균 Cost 증가 0.5 이하, 위반율 증가 1%p 이하, 제어당 Cost 증가 0.01 이하. OOD 차이 0 이하 또는 안전 한도 초과는 기각, 나머지 미충족은 미결. 구간은 모델 시드를 묶어 지도 2,000회 재표집. 새 학습 시드 변동은 반영하지 않는다.',
        '',f'일반 CRAX DarkPoint. 평가 2026122450, 각 분할 256과제. 시드 42·43·44. K=20 H=75, 이력 유지. 매회 예산 복원, Cost는 위험 접촉 물리 스텝, 위반은 매회 원 예산 초과. 평가 {total:,} 제어 스텝. Fixed는 같은 자세, Mix는 2회부터 반경 0.1, ±10도, 명령 배율 0.85–1.15. 지도 편향 ID −0.5, OOD +0.5.',
        '', 'E49 동결 Teacher actor 및 이력 추정기, Student actor 학습 0. Base는 매회 한 표본(FM Euler 16), 최초 성공 다음부터 Hold는 성공 잡음, Random은 별도 잡음, Z는 성공 코드 고정. Replay는 최초 성공 명령열을 재생하고 남는 시간에 Base를 적용. Point는 MSE 추정기. 예산 초과 성공도 포함한다.',
        '', '[전 회차](E50/episodes.md) · [시드별](E50/by_seed.csv) · [대응 구간](E50/contrasts.csv) · [성공 후 노출](E50/exposure.csv) · [사전 등록](E50/registered.md) · [설계 검토](../checks/E50-design.md)']
    for name,values in [('episodes',means),('by_seed',full),('contrasts',individual),('exposure',diag),('counts',diagnostics)]:
        csvout(OUT/(name+'.csv'),[dict(x) for x in values])
    (OUT/'episodes.md').write_text('\n'.join(ep)+'\n')
    panels+=['','로컬 W&B의 E50 · Success reuse에서 ID/episode 또는 OOD/episode 대비 cumulative_return, mean_cost, cumulative_violation을 함께 확인한다.']
    report('E50',intro+panels,verdict,paths,jobs50)

if __name__=='__main__':prepare()
