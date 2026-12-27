"""Pair within model, environment and seed. Resample Alchemy by rule."""
import json,sys
from itertools import product
import numpy as np
from partial_spec import *
from results import curves
from commit_report import metrics
from shape_publish import package,report
from outcome_report import fmt

def entry(i,s,m,rows,job='eval'):
    task,n,k,h=TASKS[ENV[i]][:4]
    meta,_=package(f'E{i}',task+' 부분 조건화',('Whole' if i==140 else 'Write')+'FM',m,s,rows,
                   environment=task,eval_seed=test(i),K=k,H=2 if i==136 else h,trials_per_split=n,
                   retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,
                   required_baselines=list(DIRECT))
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'Partial-E{i}',comparison_variable='evidence_mode',
                          updates=2000 if job=='train' else 0,
                          training_budget='2000 x 32 shared' if job=='train' else 'frozen evaluation')
    meta['tags']+=['full-history','partial-context',task]
    return meta,rows

def training(i):
    jobs=[]
    for s,h in product(SEEDS,HEADS):
        m='Fit'+h
        path=modeldir(i,s)/(m+'.msgpack')
        if not path.with_suffix('.json').exists():continue
        for u in range(500,2001,500):
            part=path if u==2000 else path.with_stem(m+str(u))
            info=json.loads(part.with_suffix('.json').read_text())
            assert digest(part)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==u
        jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    e=ENV[i]
    _,n,k,h,_,_,d,*_=TASKS[e]
    rows=[{'episode':t+1} for t in range(k)]
    data={}
    for sp in SPLITS:
        path=result(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==test(i) and f['method']==m
            fields=['world',{136:'order',137:'starts',138:'keys',139:'starts',140:'keys'}[i]]
            if i in (137,138):
                fields.append('budget')
                assert np.isfinite(f['cost']).all() and f['budget'].shape==(n,)
            for key in fields:
                np.testing.assert_array_equal(anchors.setdefault((sp,key),f[key]),f[key])
            r,l,y=f['reward'],f['length'],f['success']
            assert r.shape==l.shape==y.shape==(n,k) and np.isfinite(r).all()
            assert np.isin(y,[0,1]).all() and ((l>=1)&(l<=h)).all()
            if m in DIRECT:
                src=SOURCE[i] if i in (137,138) else e
                assert digest(path)==json.loads((out(src)/'check.json').read_text())['sha256'][path.name]
            else:
                assert f['protocol']==digest(PLAN) and f['task']==e
                mask,z=f['mask'],f['executed']
                assert z.shape==mask.shape==(n,k,d) and np.isfinite(z).all()
                np.testing.assert_allclose(f['step_reward'].sum(2)*(15 if i==136 else 1),r,atol=1.e-4)
                if i in (137,138):np.testing.assert_allclose(f['step_cost'].sum(2),f['cost'],rtol=1e-5)
                if i!=140:
                    assert not mask[:,0].any() and (mask[:,1:]>=mask[:,:-1]).all()
                    if not m.startswith('Free'):
                        head=next(a for a in HEADS if m.endswith(a))
                        np.testing.assert_array_equal(z[:,1:][mask[:,:-1]],z[:,:-1][mask[:,:-1]])
                        with np.load(result(i,s,'Free'+head,sp)) as ref:
                            prior=~ref['mask'].any(2)
                            for a in ('executed','reward','length','success','mask'):
                                np.testing.assert_allclose(f[a][prior],ref[a][prior],atol=1e-6)
                        if i==137:
                            gate=mask[:,:,0]
                            np.testing.assert_array_equal(z[:,:,:3].argmax(2)[gate],np.broadcast_to(f['world'][:,0,None],gate.shape)[gate])
                        if i in (137,138):
                            np.testing.assert_array_equal(mask[:,:,3 if i==137 else 0],r.cumsum(1)>r)
                else:assert mask.all()
            a=metrics(f)
            if m not in DIRECT and i!=140:a['retained_pct']=100.*mask.mean(-1)
            data[sp]=a
        cv=curves(a)
        for t,row in enumerate(rows):
            row.update({sp+'/'+key:float(v[t]) for key,v in cv.items()})
            row[sp+'/episode']=t+1
    return entry(i,s,m,rows),data

def build(i):
    check(i)
    task,n,k,h=TASKS[ENV[i]][:4]
    folder=out(i)
    anchors,values,paths,jobs={},{},[],[]
    for s,m in product(SEEDS,methods(i)):
        job,data=measure(i,s,m,anchors)
        jobs.append(job)
        for sp in SPLITS:
            paths.append(result(i,s,m,sp))
            values[sp,m,s]=data[sp]
    trained=training(i)
    assert len(trained)==12 and len(set(paths))==6*len(methods(i))
    jobs+=trained
    def mat(sp,m):
        return {a:np.stack([values[sp,m,s][a] for s in SEEDS]) for a in values[sp,m,42]}
    def summary(d):
        post=d['post_opportunities'].sum()
        return fmt((d['return'].sum(-1).mean(),d.get('cost',np.array(np.nan)).mean(),
                    d.get('violation',np.array(np.nan)).mean(),d['success'].mean(),
                    d['discovered'][...,-1].mean(),100*d['post_successes'].sum()/post if post else np.nan,
                    d.get('retained_pct',np.array(np.nan)).mean()))
    header='누적 Return|평균 Cost|회차 위반 %|성공 %|한 번 이상 성공 %|첫 성공 후 성공 %|고정 차원 %|'
    lines=['|분할|방법|'+header,'|'+'---|'*9]
    seeds=['|분할|방법|시드|'+header,'|'+'---|'*10]
    ep=['|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|누적 회차 성공 %|한 번 이상 성공 %|고정 차원 %|','|'+'---|'*14]
    rv={}
    def add(sp,m):
        d=mat(sp,m)
        lines.append(f'|{sp}|{m}|'+summary(d)+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s])+'|')
        cv=curves({a:v.mean(0) for a,v in d.items()})
        for t in range(k):
            cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','mean_success','discovered','retained_pct')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] if a in cv else np.nan for a in cols)+'|')
        rv[sp,m]=np.stack((d['return'].sum(-1),*(d[a].mean(-1) if a in d else np.full((3,n),np.nan) for a in ('cost','violation'))))
    for sp,m in product(SPLITS,methods(i)):add(sp,m)
    lines+=['','|분할|A − B|Δ 누적 Return|과제 95%|42 / 43 / 44|Δ 평균 Cost|Δ 회차 위반 %p|','|'+'---|'*7]
    baseline='Whole' if i==140 else 'Write'
    main={}
    size=48 if i==136 else n
    mix=np.random.default_rng(test(i)).multinomial(size,np.ones(size)/size,size=4000)/size
    for sp in SPLITS:
        def contrast(title,array):
            r,c,v=array
            byseed=r.mean(1)
            a=r.mean(0)
            if i==136:
                w=anchors[sp,'world'].astype(int)
                np.testing.assert_array_equal(np.bincount(w),np.full(48,32))
                a=np.bincount(w,weights=a)/32
            lo,hi=np.quantile(mix@a,[.025,.975])
            runs=' / '.join(f'{u:+.4f}' for u in byseed)
            lines.append(f'|{sp}|{title}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|'+fmt([c.mean(),v.mean()])+'|')
            return r.mean(),lo,hi,byseed,c.mean(),v.mean()
        gains={h:rv[sp,'Cond'+h]-rv[sp,baseline+h] for h in HEADS}
        main[sp]=contrast('Cond − '+baseline+' (4종 평균)',np.mean(list(gains.values()),0))
        for head in HEADS:
            for a,b in [('Cond',baseline),('Cond','Input'),('Input',baseline)]+([] if i==140 else [('Write','Free'),('Cond','Free')]):
                contrast(a+head+' − '+b+head,rv[sp,a+head]-rv[sp,b+head])
            if head!='FM':contrast('조건화 효과 FM − '+head,gains['FM']-gains[head])
            for m in DIRECT:contrast('Cond'+head+' − '+m,rv[sp,'Cond'+head]-rv[sp,m])
    dr,lo,hi,ds,_,_=main['OOD']
    drid=main['ID'][0]
    safe=all(main[sp][4]<=max(.01,anchors[sp,'budget'].mean()*.05) and main[sp][5]<=1 for sp in SPLITS) if i in (137,138) else True
    if not safe:decision='확대 중단 (안전 한도 초과)'
    elif drid < -DELTA[i]:decision='확대 중단 (ID 하락 한도 초과)'
    elif hi<DELTA[i]:decision='확대 중단 (실용 문턱 미달)'
    elif dr>=DELTA[i] and lo>0 and min(ds)>0:decision='재현 후보'
    else:decision='보류'
    log=['|시드|방법|업데이트|초|마지막 손실|','|'+'---|'*5]
    for meta,rows in trained:
        last=rows[-1]
        log.append(f"|{meta['config']['seed']}|{meta['config']['method']}|2000|{last['train/seconds']:.2f}|{last['train/loss']:.5f}|")
    for file,table in [('episodes',ep),('seeds',seeds),('training',log)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    details={136:'첫 +15로 확인된 각 규칙 행을 고정. 순서 OOD. 48개 규칙별 32개 과제. 규칙 단위 재표집.',
             137:'통로는 안전 통과로 확정. 도달 y는 목표 중심의 근삿값. 목표까지 고정하면 잔여 차원 없음.',
             138:'도달 xy는 센서로 측정한 대리값. 위험 8개 xy는 계속 추정.',
             139:'관측 진행도와 기록된 손끝 위치로 확인한 각 목표를 고정. 목표 중심의 근삿값. 세 목표를 달성해야 성공.',
             140:'별도 구조 진단. 공개 목표 선형항은 첫 회부터 주어짐. Whole 전체 예측, Input 공개항 조건 전체 예측, Cond 비공개 잔차 예측 후 공개항 합산 및 tanh. 동적 확정 효과를 측정하지 않음.'}
    label=f'E{i}'
    front=[f'# {label} · {task} 부분 조건화','',
           f'{decision}. 4종 평균 Cond−{baseline} OOD 누적 Return {dr:+.4f} [{lo:+.4f}, {hi:+.4f}], ID {drid:+.4f}. 문턱 {DELTA[i]}.',
           f'학습 시드 42·43·44, 평가 {test(i)}, ID·OOD 각 {n}개 K={k} H={2 if i==136 else h}, 회차 간 이력 유지. '+('예산은 매 회차 초기화.' if i in (137,138) else 'Cost·예산·위반율 해당 없음.'),
           details[i],'' if i==140 else 'Free 전체 재추정. Write 추정 후 덮어쓰기. Input 확정값을 입력하고 전체 예측 후 덮어쓰기. Cond 미확정 차원만 손실·생성. 네 조건에서 최초 확인 전 코드와 보상 일치 검산.',
           f'E{SOURCE[i]}의 공통 훈련 이력 384개, 추정기별 2,000×32, 모드 혼합 공동 학습. E{CTRL[i]} Adapt 제어기 고정. DPTFull과 ASTEROIDFull은 기존 동일 평가 세계의 별도 행동 정책.',
           '공통 세계 4,000회 paired bootstrap. 고정 모델과 개발 과제에 대한 탐색 결과, 구간에 학습 시드 불확실성 미포함. 추정기별·발견 후 조건부 통계는 부차 분석. 고정 차원은 Free에서도 고정 가능한 차원의 비중이다.',
           f'[1~{k}회차]({label}/episodes.md) · [시드별]({label}/seeds.md) · [학습]({label}/training.md). W&B는 train/updates 대 train/loss, ID 또는 OOD/episode 대 cumulative_return, mean_success 및 해당 시 mean_cost, cumulative_violation.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
