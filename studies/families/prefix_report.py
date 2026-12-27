"""Reconstruct episode metrics from paired arrays and register local W&B runs."""
import json, numpy as np
from prefix_spec import *
from results import curves, rid
from shape_publish import package,report
from commit_report import metrics

def load(e,s,m,sp):
    with np.load(raw(e,s,m,sp)) as f:d=dict(f)
    _,n,k,h,*_=TASKS[e]
    assert d['split']==sp and d['seed']==s and d['eval_seed']==eval_seed(e)
    assert d['method']==m and d['protocol']==digest(SPEC)
    assert d['reward'].shape==d['length'].shape==d['success'].shape==(n,k)
    assert ((d['length']>0)&(d['length']<=h)).all()
    assert all(np.isfinite(a).all() for a in d.values() if a.dtype.kind in 'fc')
    if e in (80,81):
        assert d['cost'].shape==(n,k) and d['budget'].shape==(n,) and (d['cost']>=0).all()
    if e==82:np.testing.assert_allclose(d['reward'],d['success']*(1-.9*d['length']/h),atol=2e-6)
    return d

def components(e):
    for c in cases(e):
        yield from (b+c for b in bases(e))
        yield from ('Fit'+a+c for a in ('Point','Gaussian','FM'))
        if 'HT' in bases(e):yield 'FitHT'+c

def jobs(e,missing=False):
    title,n,k,h,l,*_=TASKS[e]
    exp=f'E{e}'
    def ready(m,kind):
        return (ROOT/'reports/wandb'/(rid(exp,m,s)+('' if kind=='eval' else kind)+'.json')).exists()
    def job(m,kind,items):
        meta,_=package(exp,title+' Full history','DPT'+cases(e)[0],m,s,items,
            eval_seed=eval_seed(e),K=k,H=2 if e==90 else h,trials_per_split=n,retained_history=True,
            context_length=l if 'Short' in m else k*h,environment=title,
            required_baselines=['DPT','ASTEROID'],evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC))
        meta.update(job_type=kind)
        meta['tags']+=['full-history','compare-fm-gaussian']
        meta['config'].update(comparison_suite=f'Prefix-E{e}',comparison_variable='history_method',
            training_budget='estimator 2000, actor 4000, batch 64',updates=items[-1].get('train/updates',0))
        if kind!='eval':meta['id']+=kind
        return meta,items
    for s in SEEDS:
        for m in components(e):
            path=modeldir(e,s)/(m+'.json')
            if missing and (not path.exists() or ready(m,'train')):continue
            info=json.loads(path.read_text())
            assert info['protocol']==digest(SPEC) and digest(path.with_suffix('.msgpack'))==info['sha']
            items=info['rows']
            assert items[-1]['train/updates']==(2000 if m.startswith('Fit') else 4000)
            yield job(m,'train',items)
        for m in methods(e):
            if missing and (ready(m,'eval') or not all(raw(e,s,m,sp).exists() for sp in SPLITS)):continue
            rows=[{} for _ in range(k)]
            for sp in SPLITS:
                cv=curves(metrics(load(e,s,m,sp)))
                for i,row in enumerate(rows):
                    row[sp+'/episode']=i+1
                    row.update({sp+'/'+f:float(x[i]) for f,x in cv.items()})
            yield job(m,'eval',rows)

def build(e):
    title,n,k,h,l,src,d,a,threshold=TASKS[e]
    lines=[f'# E{e} · {title} · 과거 전이 접근 범위', '',
        f'학습 시드 42·43·44, 평가 시드 {eval_seed(e)}, ID와 OOD 각각 {n}과제, K={k}, H={2 if e==90 else h}. 회차 간 이력 유지.',
        f'Short 최근 {l}개, Full 최대 {k*h}개. 두 조건 동일 구조 재학습.' if e!=90 else 'Alchemy는 자동 제출까지 합친 결정 10개. Full만 사용.',
        '회차별 예산을 독립 적용한다. 위반율은 완료 회차 기준 %다.' if e in (80,81) else '비용·예산은 정의되지 않는다.',
        '공개 이력에서 직접 행동을 내는 변형이다. ASTEROID는 단계별 신규 수집으로 학습한다. 재사용 평가 과제의 탐색 결과다.',
        f'[회차별 지표와 누적, 시드별 결과](E{e}/episodes.md) · [학습량](E{e}/training.md) · [동일 이력 진단](E{e}/diagnostics.md)']
    if e in ROOM:
        lines+=['','보조 진단은 첫 회차의 동일 경로에서 보상 위치만 바꾸고 두 번째 회차를 동일하게 유지한다. 세 번째 회차 시작 시 정답 행동 확률과 짝지은 총변동거리를 기록했다. 인위적 접두이므로 일반화 평가에서 제외한다.']
        for s in SEEDS:
            f=out(e)/f'read-s{s}.json'
            if f.exists():lines.append(f'- [시드 {s} 기억 진단](E{e}/{f.name})')
    table=['','|분할|방법|누적 Return|평균 Cost|위반율 %|발견 %|첫 성공 후 성공 %|','|--|--|--:|--:|--:|--:|--:|']
    episodes=[lines[0],*lines[2:5],'','|분할|시드|방법|회차|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|발견 %|','|--|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|']
    training=['# 최종 학습량','','|시드|방법|업데이트|라벨 후보|새 전이|초|최종 손실|','|--|--|--:|--:|--:|--:|--:|']
    for s in SEEDS:
        for m in components(e):
            row=json.loads((modeldir(e,s)/(m+'.json')).read_text())['rows'][-1]
            training.append(f'|{s}|{m}|'+''.join(f'{row["train/"+f]:.5g}|' for f in ('updates','labels','fresh_steps','seconds','loss')))
    paths=[]
    scores={}
    cv={}
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    for sp in SPLITS:
        ref=None
        for m in methods(e):
            by=[]
            for s in SEEDS:
                x=load(e,s,m,sp)
                paths.append(raw(e,s,m,sp))
                design={a:x[a] for a in ('keys','starts','world','order','budget') if a in x}
                assert 'world' in design
                if ref is None:ref=design
                assert ref.keys()==design.keys()
                for a in design:np.testing.assert_array_equal(design[a],ref[a])
                by.append(metrics(x))
            vals={a:np.concatenate([t[a] for t in by]) for a in by[0]}
            scores[sp,m]=vals['return'].reshape(3,n,k).sum(-1)
            for s,t in zip((*SEEDS,'전체'),[*by,vals]):
                v=curves(t)
                for i in range(k):
                    episodes.append(f'|{sp}|{s}|{m}|{i+1}|'+''.join(fmt(v[a][i] if a in v else None)+'|' for a in
                        ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')))
            cv[sp,m]=v
            later=vals['post_opportunities'].sum()
            post=100*vals['post_successes'].sum()/later if later else None
            table.append(f'|{sp}|{m}|'+''.join(fmt(v[a][-1] if a in v else None)+'|' for a in
                ('cumulative_return','mean_cost','cumulative_violation','discovered'))+fmt(post)+'|')
    def delta(sp,b):return scores[sp,b+'Full']-scores[sp,b+'Short']
    diff=(scores['OOD','FM1Full']-scores['OOD','Gaussian1Full'] if e==90 else delta('OOD','FM1')-delta('OOD','DPT'))
    idx=np.random.default_rng(eval_seed(e)).integers(n,size=(2000,n))
    lo,hi=np.quantile(diff.mean(0)[idx].mean(1),[.025,.975])
    ok=True
    if e in (80,81):
        ok=all(cv[sp,'FM1Full'][a][-1]-cv[sp,'FM1Short'][a][-1]<=bound for sp in SPLITS
               for a,bound in [('mean_cost',.5),('cumulative_violation',1.)])
    wins=int((diff.mean(1)>0).sum())
    verdict='안전 보류' if not ok else '후속 후보' if diff.mean()>=threshold and wins>=2 and lo>0 else '실용 기각' if hi<threshold else '보류'
    name='Full FM1−Gaussian1' if e==90 else '(Full−Short) FM1 − (Full−Short) DPT'
    lines+=['',f'**원판정 {verdict}** · OOD {name} {diff.mean():+.4f}, 95% 과제 bootstrap [{lo:+.4f}, {hi:+.4f}], 문턱 {threshold}, 양수 {wins}/3.',
            '시드별 차이 '+', '.join(f'{s} {v:+.4f}' for s,v in zip(SEEDS,diff.mean(1)))+'. 구간에는 학습 시드 불확실성이 포함되지 않는다. 실용 기각은 동등성 판정이 아니다.']
    if e!=90:
        for sp in SPLITS:
            lines+=['',sp+' · Full−Short 누적 Return 차이 '+', '.join(f'{m} {delta(sp,m).mean():+.3f}' for m in bases(e)),
                'FM1의 개선량과 비교군 개선량의 차이 '+', '.join(f'{m} {(delta(sp,"FM1")-delta(sp,m)).mean():+.3f}' for m in ('DPT','ASTEROID','Gaussian1'))]
    lines+=table+['','Hold는 첫 성공 시의 초기 난수, Z는 당시의 코드로 다음 회차부터 고정한다. 첫 성공 후 성공률은 발견 시점과 과제 선택의 영향을 받는다.',
        '로컬 W&B에서 job_type=eval, config.method로 그룹화하고 ID/episode와 OOD/episode에 대해 cumulative_return, mean_cost, cumulative_violation을 본다. 학습은 train/updates와 train/loss를 사용한다.']
    (out(e)/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (out(e)/'training.md').write_text('\n'.join(training)+'\n')
    if not (out(e)/'diagnostics.md').exists():(out(e)/'diagnostics.md').write_text('오프라인 진단 대기 중.\n')
    report(f'E{e}',lines,verdict,paths,lambda:jobs(e))

if __name__=='__main__':
    import sys
    build(int(sys.argv[1]))
