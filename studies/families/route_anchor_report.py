"""E121. Recalculate from per-world results, with E120 integrity checks."""
import json
from itertools import product
from pathlib import Path
from functools import lru_cache
from route_anchor import *
import route_memory_report as old
from usage_report import interval, fmt
from results import curves
from commit_report import metrics
from shape_publish import report, package

def path(s,m,sp):
    return raw(E,s,m,sp) if m.startswith('First') else old.path(s,m,sp)

@lru_cache(None)
def load(s,m,sp):
    file=path(s,m,sp)
    if not m.startswith('First'):
        assert digest(file)==json.loads((out(120)/'check.json').read_text())['sha256'][file.name]
        return old.load(s,m,sp)
    with np.load(file) as f: d=dict(f)
    ref=load(s,m.replace('First','Memory'),sp)
    assert d['seed']==s and d['method']==m and d['split']==sp and d['eval_seed']==2026122478 and d['protocol']==digest(SPEC)
    for k in ('world','starts','budget'):np.testing.assert_equal(d[k],ref[k])
    r,c,z,p=d['reward'],d['cost'],d['z'],d['probe']
    assert r.shape==(256,20) and np.isfinite(z).all() and np.all(d['budget']==0)
    assert p.shape==(256,20,2,2,N) and np.isfinite(p).all()
    assert np.array_equal(r,d['success']) and np.isin(c,[0,1]).all() and (r+c<=1).all()
    assert ((d['length']>=1)&(d['length']<=75)).all() and (d['length'][r+c==0]==75).all()
    assert (d['passed']>=r).all() and np.array_equal(d['distance']<.115,r)
    assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
    n=r.cumsum(1)-r
    y0=d['final_xy'][np.arange(len(r)),r.argmax(1),1]
    np.testing.assert_equal(z[:,:,3],np.where(n>0,y0[:,None],d['proposed_y']))
    np.testing.assert_allclose(p[n==0][:,:,0],p[n==0][:,:,1],atol=1e-5)
    same=(ref['reward'].cumsum(1)-ref['reward'])<2
    for k in ('reward','cost','length','passed'):np.testing.assert_equal(d[k][same],ref[k][same])
    for k in ('z','final_xy'):np.testing.assert_allclose(d[k][same],ref[k][same],atol=1e-5)
    return d

def jobs():
    check()
    for s,m in product(SEEDS,ARMS):
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            d=load(s,m,sp)
            v=curves(metrics(d))
            if 'z' in d:
                v['y_mae']=np.abs(d['z'][:,:,3]-d['world'][:,1,None]).mean(0)
            if 'probe' in d:
                for i,k in enumerate(KINDS):
                    err=np.abs(d['probe'][:,:,i]-d['world'][:,1,None,None,None]).mean((0,3))
                    v[k+'_shadow_mae']=err[:,0]
                    v[k+'_mask_delta']=err[:,1]-err[:,0]
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(t[i]) for k,t in v.items()})
        meta,_=package('E121','HiddenRoute first success','MemoryFM',m,s,rows,environment='HiddenRoute',
              evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),eval_seed=2026122478,K=20,H=75,trials_per_split=256,
              retained_history=True,required_baselines=['DPT','ASTEROID'],context_length=1500,
              source_experiment=path(s,m,'ID').name.split('-')[0],reused=not m.startswith('First'))
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-E121',comparison_variable='first_vs_latest_success',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','success-memory']
        yield meta,rows

if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(lambda:iter(list(jobs())))

def build():
    lag=['# 첫 성공 후 고정 집단','두 방법 모두 10회 이내에 성공한 시드×세계의 각 방법별 첫 성공 회차를 τ로 정했다. 이후 실패도 포함한다. 방향은 실제 목표에서 통로 중심을 향할 때 양수다. 실제 최종 위치에는 충돌과 시간 만료도 포함한다.','',
         '|분할|방법|개수|τ 이후|Return|Cost|위반 %|시간 만료 %|입력 y 편향|최종 y 편향|최종 거리|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    probe=['# 같은 이력에서 두 추정기의 y 예측','lag와 같은 집단. τ+0은 최초 성공 회차 시작이므로 아직 성공을 모른다. 각 행마다 같은 공개 이력에서 같은 별도 난수 8개로 추정한다. 표본 평균은 측정에만 사용한다. 양의 보상만 0으로 바꿔도 종료와 위치가 남는다. 가린 이력은 학습 분포 밖일 수 있다. 평균 오차는 8개 표본의 평균과 정답 사이 절대 오차다.','',
           '|분할|이력 출처|개수|τ 이후|추정기|표본 MAE|평균 오차|표본 표준편차|보상 가린 MAE|Δ MAE|','|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    comparisons = {}
    records=list(jobs())
    assert len(records)==36
    intro='시드 42·43·44, 평가 2026122478. ID·OOD 각 256과제, K=20 H=75, 완료한 공개 전이를 모두 유지하며 매회 예산 0 복원. 충돌당 비용 1. ID 이동 배율 0.9–1.1, OOD 0.68–0.86. 기존 과제를 활용한 탐색적 평가다.'
    lines=['# E121 · HiddenRoute 첫 성공 위치 고정','',intro,'',
           'E81 전체 이력 추정기와 E93 Adapt 제어기를 고정했다. Project는 추정 통로만 one-hot으로 변환한다. Memory는 성공 다음 회차부터 y를 최근 성공 종료 y로 덮어쓰며 실패 후에도 유지한다. TruthAdapt는 정답을 아는 참조다. First는 첫 성공 종료 y를 이후에 고정한다. First 외 결과는 E120에서 재사용했다. 신규 학습 없음.','',
           '[전 회차와 시드](E121/episodes.md) · [대응 차이](E121/paired.md) · [성공 이후](E121/lag.md) · [동일 이력 검사](E121/probe.md) · [설계 검토](../checks/E121-design.md) · [실행 전 보완](E121/extra.md) · [설계](E121/registered.md)','',
           '|분할|방법|누적 Return|평균 비용|위반 %|최초 발견 %|','|---|---|---:|---:|---:|---:|']
    paired=['# 대응 비교',intro,'차이는 앞 방법에서 뒤 방법을 뺐다. 시드와 세계 4000회 교차 재표집 95% 구간. 시드 순서 42·43·44. 보조 대조 다중비교 미보정.','',
            '|분할|방법|기준|Δ누적 Return [95%] 및 시드별|Δ평균 비용|Δ위반 %p|','|---|---|---|---|---:|---:|']
    ep=['# 전체 회차',intro,'','|분할|방법|시드|회차|Return|누적 Return|비용|누적 비용|평균 비용|위반 %|누적 회차 위반 %|발견율 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        vals={}
        def arr(m,k):return np.stack([load(s,m,sp)[k] for s in SEEDS])
        for m in ARMS:
            for key in ('world','starts','budget'):
                x=arr(m,key)
                np.testing.assert_equal(x,np.broadcast_to(load(42,'DPTFull',sp)[key],x.shape))
            r,c=arr(m,'reward').astype(float),arr(m,'cost').astype(float)
            vals[m]=(r.sum(-1),c.mean(-1))
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{c.mean():.4f}|{100*c.mean():.3f}|{100*r.any(-1).mean():.3f}|')
            for seed,ix in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(20):
                    w=slice(j+1)
                    ep.append(f'|{sp}|{m}|{seed}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,w].sum(-1).mean():.4f}|{c[ix,...,j].mean():.4f}|{c[ix,...,w].sum(-1).mean():.4f}|{c[ix,...,w].mean():.4f}|{100*c[ix,...,j].mean():.3f}|{100*c[ix,...,w].mean():.3f}|{100*r[ix,...,w].any(-1).mean():.3f}|')
        pairs=[('First'+k,b+k) for k in KINDS for b in ('Memory','Project')]
        pairs += [('FirstFM','FirstGaussian')]+[(a,b) for a in ARMS for b in ARMS[:2] if a!=b]
        for a,b in pairs:
            dc=(vals[a][1]-vals[b][1]).mean()
            dr=vals[a][0]-vals[b][0]
            comparisons[sp,a,b]=dr,dc
            paired.append(f'|{sp}|{a}|{b}|{fmt(dr,E)}|{dc:+.5f}|{100*dc:+.3f}|')
        if sp=='ID': lines+=['',*lines[8:10]]
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1) for k in KINDS}
        i,w=np.where(np.maximum(*tau.values())<10)
        if sp=='OOD':assert len(i)==353
        last={}
        for k in KINDS:
            t=tau[k][i,w]
            for arm in ('Project','Memory','First'):
                m=arm+k
                world=arr(m,'world')[i,w]
                direction=np.sign((world[:,0]-1)*.6-world[:,1])
                for delta in (1,2,3,5,10):
                    ix=(i,w,t+delta)
                    r,c=[arr(m,key)[ix].mean(dtype=float) for key in ('reward','cost')]
                    timeout=1-r-c
                    bias=((arr(m,'z')[ix][:,3]-world[:,1])*direction).mean()
                    end=arr(m,'final_xy')[ix]
                    actual=((end[:,1]-world[:,1])*direction).mean()
                    dist=arr(m,'distance')[ix].mean()
                    lag.append(f'|{sp}|{m}|{len(i)}|{delta}|{r:.4f}|{c:.4f}|{100*c:.2f}|{100*timeout:.2f}|{bias:+.4f}|{actual:+.4f}|{dist:.4f}|')
                    if delta==10:last[m]=(timeout,bias)
            draws=arr('First'+k,'probe')
            for delta in (0,1,10):
                for j,kind in enumerate(KINDS):
                    samples=draws[i,w,t+delta,j]
                    err=np.abs(samples-world[:,1,None,None]).mean((0,2))
                    center=np.abs(samples[:,0].mean(1)-world[:,1]).mean()
                    sd=samples[:,0].std(1,ddof=1).mean()
                    probe.append(f'|{sp}|First{k}|{len(i)}|{delta}|{kind}|{err[0]:.5f}|{center:.5f}|{sd:.5f}|{err[1]:.5f}|{err[1]-err[0]:+.5f}|')
    def safe(b):return all(comparisons[sp,'FirstFM',b][1]<=.01 for sp in SPLITS)
    x=comparisons['OOD','FirstFM','MemoryFM'][0]
    y=comparisons['OOD','FirstFM','ProjectFM'][0]
    lo,hi=interval(x,E)
    mechanism=all(a<b for a,b in zip(last['FirstFM'],last['MemoryFM']))
    ok=x.mean()>=.6 and lo>0 and (x.mean(1)>0).all() and safe('MemoryFM') and mechanism
    win=y.mean()>=.6 and interval(y,E)[0]>0 and safe('ProjectFM')
    result='반복 갱신 손실 지지' if ok else '실용 기각' if hi<.6 else '보류'
    lines[3:3]=['',f'**원판정 {result}** · OOD FirstFM−MemoryFM {fmt(x,E)}. 위반율 증가폭 기준 {"통과" if safe("MemoryFM") else "미충족"}, 시간 만료·통로 방향 편향 감소 {"확인" if mechanism else "미확인"}.',
                '',f'FirstFM−ProjectFM {fmt(y,E)}. 기존 방식 대비 실용 우위 기준 {"통과" if win else "미충족"}. 시드와 세계 교차 재표집 95% 구간.']
    lines+=['','E120과 동일한 개발 과제를 사용했다. 첫 성공점의 특수성과 이후 갱신 횟수의 효과는 분리되지 않는다. 고정 집단의 입력 편향은 고정 개입에 의해 구조적으로 결정된다. 보상만 가린 조건은 성공 정보 전체를 제거하지 않는다.',
            '로컬 W&B에서 ID/episode 및 OOD/episode를 기준으로 cumulative_return, mean_cost, cumulative_violation, y_mae를 비교한다.']
    for name,body in [('paired',paired),('episodes',ep),('lag',lag),('probe',probe)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    files=[Path(__file__).parent/name for name in ('route_anchor.py','route_anchor_report.py','route_anchor_audit.py','control_run.py','prefix_world.py','prefix_model.py')]
    files+=[D/'extra.md',SPEC,*Path(__file__).parent.glob('route_memory*.py'),Path(__file__).with_name('prefix_spec.py')]
    files+=[modeldir(81,s)/('Fit'+k+'Full.msgpack') for s,k in product(SEEDS,KINDS)]
    files+=list((ROOT/'models/E93').glob('s*/Adapt.msgpack'))
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E121',lines,result,[path(s,m,sp) for s,m,sp in product(SEEDS,ARMS,SPLITS)],lambda:records)
if __name__=='__main__' and len(sys.argv)==1:build()
