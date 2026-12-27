"""Paired evaluation, P0 diagnostic and W&B payloads for E76-79."""
from functools import lru_cache
import sys
from commit_specs import *
from results import curves,csvout,rid
from shape_publish import package,report

@lru_cache(None)
def load(e,s,m,sp):
    f=raw(e,s,m,sp)
    _,n,k,h,es=TASKS[e]
    with np.load(f) as q:
        d=dict(q)
    assert (int(d['eval_seed']),int(d['seed']),str(d['split']),str(d['method']))==(es,s,sp,m)
    assert d['protocol']==digest(SPEC)
    assert all(np.isfinite(a).all() for a in d.values() if a.dtype.kind in 'fc')
    assert d['reward'].shape==d['length'].shape==(n,k)
    assert np.all((d['length']>0)&(d['length']<=h))
    if e in (76,78):assert np.isin(d['reward'],[0,1]).all() and (d['cost']>=0).all()
    if e==79:np.testing.assert_allclose(d['reward'],(d['reward']>0)*(1-.9*d['length']/h),atol=2e-6)
    return d

def metrics(d):
    r=d['reward'].astype(float)
    success=d.get('success',r>0).astype(float)
    later=success.cumsum(1)>success
    a={'return':r,'success':100*success,'discovered':100.*(success.cumsum(1)>0),
       'length':d['length'],'post_opportunities':later,'post_successes':later*success}
    if 'budget' in d:
        a.update(cost=d['cost'],violation=100.*(d['cost']>d['budget'][:,None]))
    return a

def jobs(e,subset=None):
    task,n,k,h,es=TASKS[e]
    for m in methods(e):
        for s in SEEDS:
            if subset is not None and (m,s) not in subset:continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                cv=curves(metrics(load(e,s,m,sp)))
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row.update({sp+'/'+f:float(x[i]) for f,x in cv.items()})
            def job(kind,items):
                meta,_=package('E'+str(e),task+' commitment','FMBase',m,s,items,
                           eval_seed=es,K=k,H=h,trials_per_split=n,retained_history=True,environment=task,
                           required_baselines=['DPT','ASTEROID'],evaluation_protocol=SPEC.name,
                           teacher='privileged expert',estimator=m,research_topic='commitment')
                meta.update(job_type=kind)
                meta['tags']+=['commitment','compare-fm-gaussian']
                meta['config'].update(comparison_suite=f'Commit-E{e}',comparison_variable='history_noise_policy',
                                      training_budget='see '+SPEC.name)
                if kind=='train':
                    meta['id']+='train'
                    meta['config'].update(updates=items[-1]['train/updates'])
                return meta,items
            yield job('eval',rows)
            info=folder(e,s)/(m+'.json')
            if m in ('DPT','ASTEROID') and info.exists():
                yield job('train',json.loads(info.read_text())['rows'])

def interval(v,es):
    v=np.asarray(v)
    ids=np.random.default_rng(es).integers(v.shape[1],size=(5000,v.shape[1]))
    return np.quantile(np.nanmean(v[:,ids],axis=2).mean(0),[.025,.975])
def decide(v,minimum,es,safe=True):
    score=np.nanmean(v,axis=1)
    lo,hi=interval(v,es)
    if not safe:result='보류'
    elif score.mean()>=minimum and lo>0 and (score>0).sum()>=2:result='후속 후보'
    elif hi<minimum:result='실용 기각'
    else:result='보류'
    return result,f'{score.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · {(score>0).sum()}/3'

def mechanism(lines):
    lines+=['','## P0 · 첫 성공 바로 다음 회차만 비교','',
            '같은 최초 성공 회차에 교환 상대가 있는 경우만 포함한다. 차이와 구간은 성공률 %p다. 분산 비는 첫 명령 두 축의 분산 합 비율이다. 경계는 코드 좌표의 ±1 질량이다.']
    for sp in SPLITS:
        for a in ('FM','Gaussian'):
            data={key:[] for key in ('Hold','SwapHold','Base','SwapBase','OmitHold')}
            eligible=paired=0
            gaps=[];ratio=[];edges=[]
            for s in SEEDS:
                ref=load(76,s,a+'Base',sp)
                hit=ref['reward']>0
                first=np.where(hit,np.arange(20),20).min(1)
                donors=ref['donor']
                valid=first<19
                use=valid&(donors!=np.arange(len(first)))
                assert (first[donors]==first).all()
                eligible+=valid.sum();paired+=use.sum()
                gaps.extend(abs(ref['budget'][use]-ref['budget'][donors[use]]))
                ix=np.flatnonzero(use)
                assert len(ix)>0
                at=(ix,first[ix]+1)
                for key in data:
                    d=load(76,s,a+key,sp)
                    x=np.full(len(hit),np.nan)
                    x[ix]=d['reward'][at]*100
                    data[key].append(x)
                pair=[load(76,s,a+v,sp) for v in ('Hold','SwapHold')]
                variances=[v['action'][at].var(0).sum() for v in pair]
                ratio.append(variances[0]/max(variances[1],1e-10))
                edges.append([(abs(v['z'][at])>=1.).mean() for v in pair])
            hold=np.subtract(data['Hold'],data['SwapHold'])
            fresh=np.subtract(data['Base'],data['SwapBase'])
            omit=np.subtract(data['Hold'],data['OmitHold'])
            ok=paired/eligible>=.8 and .8<=np.mean(ratio)<=1.25
            verdict,ci=decide(hold,3,2026122476,ok)
            if verdict=='후속 후보' and decide(omit,3,2026122476)[0]!='후속 후보':verdict='보류(삭제 대조 미지지)'
            lines+=['',f'{sp} {a} · {verdict} · Hold−SwapHold {ci}, Base−SwapBase {decide(fresh,3,2026122476)[1]}, 상호작용 {decide(hold-fresh,3,2026122476)[1]}, Hold−OmitHold {decide(omit,3,2026122476)[1]}',
                    f'매칭 {paired}/{eligible}, 예산 절대차 {np.mean(gaps):.2f}, 분산 비 {np.mean(ratio):.3f}, 경계 질량 {np.mean(edges,0).round(4).tolist()}']
def verify(e,s,m,sp):
    d=load(e,s,m,sp)
    base=load(e,42,'FMBase',sp)
    for key in ('world','budget','offsets','gains','keys','starts'):
        if key in base:np.testing.assert_array_equal(d[key],base[key])
    if m.startswith(('FM','Gaussian')) and 'Base' not in m and (m!='FMRelationHold' or e!=76):
        tag=m.split('Relation')[0]+'Relation' if 'Relation' in m else ('FM' if m.startswith('FM') else 'Gaussian')
        b=load(e,s,tag+'Base',sp)
        success=b.get('success',b['reward']>0)
        before=success.cumsum(1)==success
        for f in ('reward','cost','length','success'):
            if f in b:np.testing.assert_allclose(b[f][before],d[f][before],atol=1e-6)
    for f in ('DPT','ASTEROID'):
        if m==f and not (m=='DPT' and e==79):
            path=folder(e,s)/m
            meta=json.loads(path.with_suffix('.json').read_text())
            assert meta['sha']==digest(path.with_suffix('.pt' if e in (77,78) else '.msgpack'))
            assert meta['rows'][-1]['train/updates']==(3000 if e in (77,78) else 4000)
    return metrics(d)
def build(e):
    check(e)
    title,n,k,h,es=TASKS[e]
    lines=[f'# E{e} · {title} · 성공 이후 유지','',
           f'42·43·44, 평가 {es}, ID·OOD 각각 공통 {n}과제, K={k}, H={h}. 회차 간 공개 이력 유지. 시드 균등 평균. 지도 단위 짝지은 95% 구간에 학습 시드 불확실성은 포함되지 않는다.',
           f'[전 회차](E{e}/episodes.md) · [시드별](E{e}/seeds.csv) · [대조](E{e}/paired.csv) · [학습량](E{e}/training.csv) · [설계 보완](../../../../research/protocols/20261220_commitment_checks.md)']
    lines+=[{76:'Mix 교란, 회차마다 예산 복원. 첫 성공 뒤 Hold는 초기 난수만 재사용, Z는 코드 고정, Replay는 명령 재생. Adaptive는 E68 ID로부터 학습했다. 다른 이력을 주입하면 잘못된 정보가 해로울 수 있다. DPT와 ASTEROID는 연속 평균 행동 MSE이며 사전 훈련과 이력 길이가 다르다.',
             77:'미관측 목표 3개, K3. 비용·예산 없음. 직접 정책은 저수준 행동을 학습하고 계획 방식은 전용 제어기를 사용한다. 이 비교로 표현 효과를 분리할 수 없다.',
             78:'통로 충돌 비용 1, 예산 0. 직접 정책은 이동 명령을 학습하고 계획 방식은 전용 제어기를 사용한다. 이 비교로 표현 효과를 분리할 수 없다.',
             79:'E60·64의 동일한 평가 과제와 기존 대조군을 재사용한 개발 비교. 비용·예산 없음. Base는 스텝마다 재추출, Hold는 최초 성공 행동의 난수만 고정한다.'}[e]]
    verdict=[]
    episodes=['# 회차별 적응 곡선','']
    seedrows=[];pairs=[];train=[]
    allvals={}
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|방법|누적 Return / 평균 Cost / 위반 %|완주 회차 %|5회 이내 / 최종 발견 %|기회당 재성공 %|','|---|---|---|---|---|']
        for m in methods(e):
            rows=[verify(e,s,m,sp) for s in SEEDS]
            x={f:np.stack([d[f] for d in rows]) for f in rows[0]}
            allvals[sp,m]=x
            for s,d in zip(SEEDS,rows):
                seedrows.append(dict(split=sp,method=m,seed=s,**{f:float(v[-1]) for f,v in curves(d).items()}))
                info=folder(e,s)/(m+'.json')
                if sp=='ID' and info.exists():
                    obj=json.loads(info.read_text())
                    train.append(dict(method=m,seed=s,expert_queries=obj['expert_queries'],**obj['rows'][-1]))
            y=curves({f:v.reshape(-1,k) for f,v in x.items()})
            def cell(f,i):return f'{y[f][i]:.3f}' if f in y else '—'
            num=x['post_opportunities'].sum()
            post=f"{100*x['post_successes'].sum()/num:.2f}" if num else '—'
            lines.append(f"|{m}|{cell('cumulative_return',-1)} / {cell('mean_cost',-1)} / {cell('cumulative_violation',-1)}|{cell('mean_success',-1)}|{cell('discovered',min(k,5)-1)} / {cell('discovered',-1)}|{post}|")
            episodes+=['',f'## {sp} · {m}','','|k|R|C|위반 %|누적 R|누적 C|평균 C|누적 회차 위반 %|성공 %|발견 %|','|---|---|---|---|---|---|---|---|---|---|']
            for i in range(k):episodes.append('|'+str(i+1)+'|'+'|'.join(cell(f,i) for f in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','discovered'))+'|')
    assert set(map(bytes,load(e,42,'FMBase','ID')['world'])).isdisjoint(map(bytes,load(e,42,'FMBase','OOD')['world'])) if e!=79 else True
    def contrast(m,b):
        safe=True
        for sp in SPLITS:
            x,y=allvals[sp,m],allvals[sp,b]
            dr=(x['return']-y['return']).sum(-1)
            ds=(x['success']-y['success']).mean(-1)
            diff=dict(split=sp,method=m,baseline=b,delta_return=dr.mean(),delta_success_pp=ds.mean())
            if 'cost' in x:
                dc=(x['cost']-y['cost']).mean()
                dv=(x['violation']-y['violation']).mean()
                rate=lambda v:v['cost'].sum()/v['length'].sum()
                du=rate(x)-rate(y)
                diff.update(delta_cost=dc,delta_violation_pp=dv,delta_cost_per_control=du)
                if e==76:safe &= dc<=.5 and dv<=1 and du<=.01
            if sp=='ID' and e==76:safe &= dr.mean()>=-.25
            pairs.append(diff)
        return decide(dr if e==76 else ds,.5 if e==76 else 3,es,safe)
    lines+=['','## OOD 주대조','']
    comparisons=[('FMHold',b) for b in ('DPT','ASTEROID','GaussianHold')]
    if e==76:
        comparisons+=[(a+'Adaptive',a+'Hold') for a in ('FM','Gaussian')]
        mechanism(lines)
    else:comparisons.insert(0,('FMHold','FMBase'))
    lines+=['','누적 Return 차이' if e==76 else '완주 회차율 차이 %p','']
    for m,b in comparisons:
        rule,ci=contrast(m,b)
        if 'Adaptive' in m and rule=='후속 후보':
            get=lambda name:allvals['OOD',name]['return'].mean()
            if any(get(m)<get(m.replace('Adaptive',v)) for v in ('R95','R99','Gate','Base')):rule='보류(대조 우위 미달)'
        lines.append(f'- {m}−{b} {rule} · {ci}')
        verdict.append(f'{m}−{b} {rule}')
    for m in methods(e):
        for b in ['DPT','ASTEROID','FMBase','GaussianHold']:
            if m!=b and (m,b) not in comparisons:contrast(m,b)
    lines+=['','모든 필수 대조를 넘지 못하면 일반 우위는 보류한다. 기전 검증과 정책 비교는 별도로 판단한다.',
            '로컬 W&B는 config.comparison_suite=Commit-E'+str(e)+'에서 method로 묶어 ID 또는 OOD의 episode별 cumulative_return, mean_cost, cumulative_violation, discovered, train/updates별 train/loss를 확인한다.']
    d=out(e)
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    csvout(d/'paired.csv',pairs);csvout(d/'seeds.csv',seedrows);csvout(d/'training.csv',train)
    paths=[raw(e,s,m,sp) for m in methods(e) for s in SEEDS for sp in SPLITS]
    report('E'+str(e),lines,verdict,paths,lambda:jobs(e))
if __name__=='__main__':
    e=int(sys.argv[1])
    if len(sys.argv)==2:build(e)
    else:
        from e40_stream import main
        main(lambda:jobs(e))
