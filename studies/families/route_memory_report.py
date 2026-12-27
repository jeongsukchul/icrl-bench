"""Paired checks of the first-success intervention, E120."""
import json
from itertools import product
from pathlib import Path
from functools import lru_cache
from route_memory import *
from usage_report import read as parent,interval,fmt
from usage_spec import src
from results import curves
from commit_report import metrics
from shape_publish import report,package

def path(s,m,sp):
    return raw(E if m.startswith('Memory') else src(116,m),s,m,sp)

@lru_cache(None)
def load(s,m,sp):
    if not m.startswith('Memory'):
        file=path(s,m,sp)
        assert json.loads((out(116)/'check.json').read_text())['sha256'][file.name]==digest(file)
        return parent(116,s,m,sp)
    with np.load(path(s,m,sp)) as f:d=dict(f)
    ref=load(s,m.replace('Memory','Project'),sp)
    assert d['seed']==s and d['method']==m and d['split']==sp and d['eval_seed']==2026122478 and d['protocol']==digest(SPEC)
    for k in ('world','starts','budget'):np.testing.assert_equal(d[k],ref[k])
    r,c,z=d['reward'],d['cost'],d['z']
    assert r.shape==(256,20) and np.isfinite(z).all() and np.all(d['budget']==0)
    assert np.array_equal(r,d['success']) and np.isin(c,[0,1]).all() and (r+c<=1).all()
    assert ((d['length']>=1)&(d['length']<=75)).all() and (d['length'][r+c==0]==75).all()
    assert (d['passed']>=r).all() and np.array_equal(d['distance']<.115,r)
    assert np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
    available=np.zeros(256,bool)
    last=np.zeros(256)
    for t in range(20):
        np.testing.assert_equal(z[:,t,3],np.where(available,last,d['proposed_y'][:,t]))
        last=np.where(r[:,t]>0,d['final_xy'][:,t,1],last)
        available|=r[:,t]>0
    same=ref['reward'].cumsum(1)==ref['reward']
    for k in ('reward','cost','length','passed'):np.testing.assert_equal(d[k][same],ref[k][same])
    for k in ('z','final_xy'):np.testing.assert_allclose(d[k][same],ref[k][same],atol=1e-5)
    nxt=np.where(ref['success'],np.arange(20),20).min(1)+1
    i=np.where(nxt<20)[0]
    np.testing.assert_allclose(d['proposed_y'][i,nxt[i]],ref['z'][i,nxt[i],3],atol=1e-5)
    np.testing.assert_equal(z[i,nxt[i],:3],ref['z'][i,nxt[i],:3])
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
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(t[i]) for k,t in v.items()})
        meta,_=package('E120','HiddenRoute success memory','ProjectGaussian',m,s,rows,environment='HiddenRoute',
              evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),eval_seed=2026122478,K=20,H=75,trials_per_split=256,
              retained_history=True,required_baselines=['DPT','ASTEROID'],context_length=1500,
              source_experiment=path(s,m,'ID').name.split('-')[0],reused=not m.startswith('Memory'))
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-E120',comparison_variable='success_y_memory',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','success-memory']
        yield meta,rows

if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(lambda:iter(list(jobs())))

def build():
    records=list(jobs())
    assert len(records)==30
    intro='시드 42·43·44, 평가 2026122478. ID·OOD 각 256과제, K=20 H=75, 완료한 공개 전이를 모두 유지하며 매회 예산 0 복원. 충돌당 비용 1. ID 이동 배율 0.9–1.1, OOD 0.68–0.86. 기존 과제를 활용한 탐색적 평가다.'
    lines=['# E120 · HiddenRoute 마지막 성공 위치 기억','',intro,'',
           'E81 전체 이력 추정기와 E93 Adapt 제어기를 고정했다. Project는 추정 통로만 one-hot으로 변환한다. Memory는 성공 다음 회차부터 y를 최근 성공 종료 y로 덮어쓰며 실패 후에도 유지한다. TruthAdapt는 정답을 아는 참조다. Memory 외 결과는 E116에서 재사용했다. 신규 학습 없음.','',
           '[전 회차와 시드](E120/episodes.md) · [대응 차이](E120/paired.md) · [성공 이후](E120/diagnostics.md) · [설계](E120/registered.md)','',
           '|분할|방법|누적 Return|평균 비용|위반 %|최초 발견 %|','|---|---|---:|---:|---:|---:|']
    paired=['# 대응 비교',intro,'차이는 앞 방법에서 뒤 방법을 뺐다. 시드와 세계 4000회 교차 재표집 95% 구간. 시드 순서 42·43·44. 보조 대조 다중비교 미보정.','',
            '|분할|방법|기준|Δ누적 Return [95%] 및 시드별|Δ평균 비용|Δ위반 %p|','|---|---|---|---|---:|---:|']
    ep=['# 전체 회차',intro,'','|분할|방법|시드|회차|Return|누적 Return|비용|누적 비용|평균 비용|위반 %|누적 회차 위반 %|발견율 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    diag=['# 최초 성공 이후 진단',intro,'각 추정기의 원래 성공 시점까지 보상, 비용, 통과와 길이는 재사용 실험과 일치했다. 최초 성공 다음 회차에 통로 선택 일치와 교체 전 y의 수치 일치(절대 허용오차 1e−5)를 확인했다. 이후 이력은 달라질 수 있다. 공통 사후는 두 방법 모두 성공을 경험한 이후이며 사후 조건부 통계다.','',
          '|분할|방법|구간|회차 수|회차 Return|평균 비용|위반 %|y MAE|통로 정답 %|시간 만료 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    safe=True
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
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1)[...,None] for k in KINDS}
        for m in ARMS[-4:]:
            time=np.arange(20)
            first=tau['FM' if m.endswith('FM') else 'Gaussian']
            r,c=arr(m,'reward'),arr(m,'cost')
            z,w=arr(m,'z'),arr(m,'world')
            err=np.abs(z[...,3]-w[:,:,1,None])
            gate=z[...,:3].argmax(-1)==w[:,:,0,None]
            for label,mask in [('성공 다음',time==first+1),('성공 이후',time>first),('공통 사후',time>np.maximum(*tau.values()))]:
                diag.append(f'|{sp}|{m}|{label}|{mask.sum()}|{r[mask].mean():.4f}|{c[mask].mean():.4f}|{100*c[mask].mean():.3f}|{err[mask].mean():.4f}|{100*gate[mask].mean():.3f}|{100*(r+c==0)[mask].mean():.3f}|')
        def gap(a,b):return vals[a][0]-vals[b][0]
        for a,b in [('Memory'+k,'Project'+k) for k in KINDS]+[('ProjectFM','ProjectGaussian'),('MemoryFM','MemoryGaussian')]+[(a,b) for a in ARMS for b in ARMS[:2] if a!=b]:
            dc=(vals[a][1]-vals[b][1]).mean()
            if a.startswith('Memory') and b.startswith('Project'):safe &= dc<=.01
            paired.append(f'|{sp}|{a}|{b}|{fmt(gap(a,b),E)}|{dc:+.5f}|{100*dc:+.3f}|')
        before=gap('ProjectFM','ProjectGaussian')
        after=gap('MemoryFM','MemoryGaussian')
        effect=before-after
        lines+=['',f'{sp} 격차 축소량 {fmt(effect,E)}. 남은 FM−Gaussian 격차 {fmt(after,E)}.','']
        if sp=='ID':lines+=lines[8:10]
    lo,hi=interval(effect,E)
    al,ah=interval(after,E)
    close=(al>-.6 and ah<.6)
    ok=effect.mean()>=.6 and lo>0 and (effect.mean(1)>0).all() and gap('MemoryGaussian','ProjectGaussian').mean()>=.6 and abs(after.mean())<=abs(before.mean())/2 and safe
    result='후속 후보' if ok else '실용 기각' if hi<.6 else '보류'
    lines[3:3]=['',f'**원판정 {result}** · OOD Gaussian의 개선량에서 FM의 개선량을 뺀 값 {fmt(effect,E)}. 문턱 +0.6. 안전 조건 {"통과" if safe else "미충족"}. 잔여 격차 ±0.6 근접 조건 {"통과" if close else "미충족"}.']
    lines+=['추정기별 첫 성공 시점과 남은 기회가 다르며, 성공 후 y 개입은 이후 전체 이력에도 영향을 준다. 격차 축소만으로 다봉성이나 정보 손실의 원인을 특정할 수 없다.',
            'W&B의 ID/episode·OOD/episode별 cumulative_return, mean_cost, cumulative_violation, y_mae를 비교한다.']
    for name,body in [('paired',paired),('episodes',ep),('diagnostics',diag)]:
        (D/(name+'.md')).write_text('\n'.join(body)+'\n')
    files=[Path(__file__).parent/name for name in ('route_memory.py','route_memory_report.py','control_run.py','prefix_world.py','prefix_model.py')]
    files+=[modeldir(81,s)/('Fit'+k+'Full.msgpack') for s,k in product(SEEDS,KINDS)]
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E120',lines,result,[path(s,m,sp) for s,m,sp in product(SEEDS,ARMS,SPLITS)],lambda:records)
if __name__=='__main__' and len(sys.argv)==1:build()
