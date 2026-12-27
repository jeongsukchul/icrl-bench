"""Paired replication E122. Cross training seeds with worlds within each set."""
import json
from itertools import product
from functools import lru_cache
from reward_transfer import *
from results import curves
from commit_report import metrics
from shape_publish import package,report

@lru_cache(None)
def load(s,m,sp):
    with np.load(raw(122,s,m,sp)) as f:d=dict(f)
    assert d['seed']==s and d['method']==m and d['split']==sp and d['protocol']==digest(PLAN)
    np.testing.assert_equal(d['eval_seed'],ES)
    for name in ('world','starts'):
        np.testing.assert_equal(d[name],np.concatenate([route(es,sp)[name] for es in ES]))
    r,c=d['reward'],d['cost']
    assert r.shape==c.shape==(768,20) and np.isin(c,[0,1]).all() and np.isin(r,[0,1]).all()
    assert np.array_equal(r,d['success']) and (r+c<=1).all() and np.all(d['budget']==0)
    assert ((d['length']>=1)&(d['length']<=75)).all() and (d['length'][r+c==0]==75).all()
    if 'z' not in d:
        assert m in SOURCES+('TruthAdapt',)
        return d
    z=d['z']
    assert np.isfinite(z).all() and np.isin(z[:,:,:3],[0,1]).all() and (z[:,:,:3].sum(-1)==1).all()
    xy=d['final_xy']
    np.testing.assert_equal(np.hypot(xy[:,:,0]-1,xy[:,:,1]-d['world'][:,1,None])<.115,r)
    saved=np.zeros(len(r))
    hits=r.cumsum(1)-r
    for i in range(20):
        use=(hits[:,i]>0)&(not m.startswith('Project'))
        np.testing.assert_equal(z[:,i,3],np.where(use,saved,d['proposed_y'][:,i]))
        keep=(m.startswith('First')&(hits[:,i]>=1))|(m.startswith('Second')&(hits[:,i]>=2))
        saved=np.where((r[:,i]>0)&~keep,xy[:,i,1],saved)
    if not m.startswith('Project'):
        ref=load(s,('Project' if m.startswith('Memory') else 'Memory')+('FM' if m.endswith('FM') else 'Gaussian'),sp)
        n=1 if m.startswith('Memory') else 2 if m.startswith('First') else 3
        same=hits<n
        for name in ('reward','length','passed','cost'):np.testing.assert_equal(d[name][same],ref[name][same])
        np.testing.assert_allclose(z[same],ref['z'][same],atol=1.e-5)
    return d

def jobs():
    guard(122)
    for s,m in product(SEEDS,ARMS):
        rows=[{} for _ in range(20)]
        for sp in SPLITS:
            d=load(s,m,sp)
            v=curves(metrics(d))
            if 'z' in d:v['y_mae']=np.abs(d['z'][:,:,3]-d['world'][:,1,None]).mean(0)
            for i,row in enumerate(rows):
                row[sp+'/episode']=i+1
                row.update({sp+'/'+k:float(t[i]) for k,t in v.items()})
        meta,_=package('E122','HiddenRoute new worlds','ProjectFM',m,s,rows,environment='HiddenRoute',
              evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),eval_seeds=list(ES),K=20,H=75,trials_per_split=768,
              retained_history=True,required_baselines=['DPT','ASTEROID'],context_length=1500)
        meta['job_type']='eval'
        meta['config'].update(comparison_suite='Usage-E122',comparison_variable='first_success_replication',training_budget='frozen, 0 updates')
        meta['tags']+=['full-history','reward-transfer']
        yield meta,rows

def interval(a):
    rng=np.random.default_rng(2026122622)
    i=rng.integers(3,size=(4000,3,1))
    w=rng.integers(256,size=(4000,3,256))+256*np.arange(3)[None,:,None]
    return np.quantile(a[i,w.reshape(4000,1,-1)].mean((1,2)),[.025,.975])

def fmt(a):
    l,h=interval(a)
    return f'{a.mean():+.4f} [{l:+.4f}, {h:+.4f}]'

def build():
    records=list(jobs())
    assert len(records)==33
    title='학습 42·43·44. 평가 2026123001·2026123011·2026123021 각각 ID/OOD 256세계, 분할당 768. K20 H75, 회차 간 전체 공개 이력 유지, 회차마다 예산 0. 충돌 비용 1. 동결 가중치 평가.'
    table=['|분할|방법|누적 Return|평균 Cost|위반 %|발견 %|','|---|---|---:|---:|---:|---:|']
    lines=['# E122 · HiddenRoute 새 평가 세계','',title,'','Project는 y 재추정, Memory는 최신 성공점, First는 첫 성공점, Second는 첫 성공 뒤 두 번째 성공에서 한 번 더 갱신하고 고정한다. 추정 통로는 매회 one-hot 투영한다. TruthAdapt는 특권 참조.','',
      '[전 회차](E122/episodes.md) · [평가·학습 시드](E122/seeds.md) · [대응 비교](E122/paired.md) · [설계 검토](../checks/E122-123-design.md)','']
    paired=['# 대응 차이',title,'시드와 묶음 내 세계 대응 재표집 4000회 95% 구간. 차이는 앞에서 뒤를 뺐다. 시드 순서는 위와 같다. 보조 대조 다중 검정 미보정.','',
     '|분할|방법|기준|ΔReturn|Δ평균 비용|Δ위반 %p|평가별 ΔR|학습별 ΔR|','|---|---|---|---|---|---|---|---|']
    ep=['# 전 회차',title,'','|분할|방법|학습|평가|회차|Return|누적 Return|비용|누적 비용|평균 비용|위반 %|누적 회차 위반 %|발견 %|','|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    seeds=['# 시드별 결과',title,'','|분할|방법|학습|평가|누적 Return|평균 비용|위반 %|발견 %|','|---|---|---|---|---:|---:|---:|---:|']
    safe=True
    for sp in SPLITS:
        lines+=table
        vals={}
        for m in ARMS:
            r,c=[np.stack([load(s,m,sp)[key] for s in SEEDS]).astype(float) for key in ('reward','cost')]
            vals[m]=r.sum(2),c.mean(2)
            lines.append(f'|{sp}|{m}|{r.sum(2).mean():.4f}|{c.mean():.4f}|{c.mean()*100:.3f}|{100*r.any(2).mean():.3f}|')
            for s,i in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                for es,w in [('평균',slice(None)),*zip(ES,[slice(256*j,256*j+256) for j in range(3)])]:
                    a,b=r[i,w].reshape(-1,20),c[i,w].reshape(-1,20)
                    seeds.append(f'|{sp}|{m}|{s}|{es}|{a.sum(1).mean():.4f}|{b.mean():.5f}|{100*b.mean():.3f}|{100*a.any(1).mean():.3f}|')
                    for j in range(20):
                        u,v=a[:,:j+1],b[:,:j+1]
                        ep.append(f'|{sp}|{m}|{s}|{es}|{j+1}|{a[:,j].mean():.5f}|{u.sum(1).mean():.5f}|{b[:,j].mean():.5f}|{v.sum(1).mean():.5f}|{v.mean():.5f}|{100*b[:,j].mean():.3f}|{100*v.mean():.3f}|{100*u.any(1).mean():.3f}|')
        lines+=['']
        pairs=[('First'+k,b+k) for k in EST for b in ('Project','Memory','Second')]+[(m+'FM',m+'Gaussian') for m in MODES]+[(a,b) for a in ARMS for b in SOURCES if a!=b]
        for a,b in pairs:
            dr,dc=[u-v for u,v in zip(vals[a],vals[b])]
            by=dr.reshape(3,3,256).mean((0,2))
            triple=lambda x:', '.join(f'{t:+.3f}' for t in x)
            paired.append(f'|{sp}|{a}|{b}|{fmt(dr)}|{dc.mean():+.5f}|{fmt(dc*100)}|{triple(by)}|{triple(dr.mean(1))}|')
            if (a,b)==('FirstFM','ProjectFM'):
                safe &= dc.mean()<=.01
                if sp=='OOD':primary,per=dr,by
    lo,hi=interval(primary)
    ok=primary.mean()>=.6 and lo>0 and np.all(per>0) and safe
    verdict='새 세계 재현' if ok else '실용 기각' if hi<.6 else '보류'
    lines[3:3]=['',f'**원판정 {verdict}** · OOD FirstFM−ProjectFM {fmt(primary)}, 평가별 {triple(per)}. 기준 +0.6, 양 분할 위반율 증가 ≤1%p {"충족" if safe else "미충족"}.']
    for name,body in [('episodes',ep),('seeds',seeds),('paired',paired)]:
        (out(122)/(name+'.md')).write_text('\n'.join(body)+'\n')
    lines+=['기존 학습 시드의 새 세계 재평가다. 마지막 위치 고정과 입력 잡음 제거, 성공 정보 재활용이 동시에 달라진다. W&B ID·OOD/episode에 cumulative_return, mean_cost, cumulative_violation.']
    report('E122',lines,verdict,[raw(122,s,m,sp) for s,m,sp in product(SEEDS,ARMS,SPLITS)],lambda:records)
if __name__=='__main__':
    if sys.argv[1:]==['upload']:
        from e40_stream import main
        main(jobs)
    else:build()
