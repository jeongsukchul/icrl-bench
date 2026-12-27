from control_checks import *
from shape_publish import package,report
from results import curves
from commit_report import metrics
from functools import lru_cache
from itertools import product
old=('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
def settings(e):
    if e==114:return 2026122513,256,3,300,old+REACH,REACH[-3:-1],'TruthFM','FM1Full','Reacher10'
    return 2026122461,50,10,500,old+('BCFM','SawyerTruth')+PUSH,PUSH[4:],'ExpertApproach','ASTEROIDFull','Push'
def parent(e,m):
    if m in old:return 113 if e==114 else 89
    if m in ('BCFM','SawyerTruth'):return 91
    return e
@lru_cache(None)
def read(e,s,m,sp):
    es,n,k,h,*_=settings(e)
    src=parent(e,m)
    if src!=e:d=original(src,s,m,sp)
    else:
        with np.load(raw(e,s,m,sp)) as f:d=dict(f)
        assert d['protocol']==digest(PLAN)
    assert d['method']==m and d['seed']==s and d['eval_seed']==es and d['split']==sp
    for key in ('reward','success','length'):
        assert d[key].shape==(n,k) and np.isfinite(d[key]).all()
    assert (d['length']==h).all() and np.isin(d['success'],[0,1]).all()
    ref=original(parent(e,old[0]),42,old[0],sp)
    np.testing.assert_array_equal(d['world'],ref['world'])
    if e==114:
        np.testing.assert_array_equal(d['starts'],ref['starts'])
        v=d['progress']
        assert v.shape==(n,k) and (v>=0).all() and (v<=10).all()
        np.testing.assert_array_equal(v==10,d['success'])
    elif src==e:
        assert (d['aligned']>=d['ready']).all()
        for field in ('aligned','ready','share','switches'):
            assert d[field].shape==(n,k) and np.isfinite(d[field]).all()
        assert np.isin(d['ready'],[0,1]).all() and (d['share']>=0).all() and (d['share']<=1.00001).all()
    return d
def trainrows(e,s,m):
    path=modeldir(e,s)/(m+'.json')
    a=json.loads(path.read_text())
    assert a['sha']==digest(path.with_suffix('.msgpack')) and a['protocol']==digest(PLAN)
    row=a['rows'][-1]
    assert row['train/updates']==4000 and row['train/labels']==(460800 if e==114 else 160000)
    assert row['train/fresh_steps']==(0 if e==114 else 880000)
    return a['rows']
def jobs(e,partial=False):
    es,n,k,h,methods,trained,main,base,title=settings(e)
    for s in SEEDS:
        for kind,names in [('eval',methods),('train',trained)]:
            for m in names:
                src=parent(e,m)
                if kind=='train':
                    if partial and not (modeldir(e,s)/(m+'.json')).exists():continue
                    rows=trainrows(e,s,m)
                else:
                    if partial and not all(raw(src,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(k)]
                    for sp in SPLITS:
                        d=read(e,s,m,sp)
                        cv=curves(metrics(d))
                        if e==114:cv['mean_goals']=d['progress'].mean(0)
                        elif src==e:cv.update(ready_rate=d['ready'].mean(0)*100,expert_share=d['share'].mean(0)*100,
                                               switches=d['switches'].mean(0))
                        for i,row in enumerate(rows):
                            row[sp+'/episode']=i+1
                            row.update({sp+'/'+key:float(v[i]) for key,v in cv.items()})
                name='E'+str(e)
                meta,_=package(name,title+' control',base,m,s,rows,environment=title,evaluation_protocol=PLAN.name,
                    protocol_sha=digest(PLAN),eval_seed=es,K=k,H=h,trials_per_split=n,retained_history=True,
                    required_baselines=['DPT','ASTEROID'],context_length=k*h,source_experiment='E'+str(src),
                    reused=src!=e,shared_reference=m in ('Expert','SawyerTruth'))
                meta['job_type']=kind
                if kind=='train':meta['id']+='train'
                meta['config'].update(comparison_suite=title+'-'+name,training_budget='4000 x 64' if m in trained else 'frozen reference',
                           attempt=2 if m in REACH[-3:-1] else 1,updates=rows[-1].get('train/updates',0))
                meta['tags']+=['full-history','control-diagnostic']
                if partial and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
                yield meta,rows
def contrast(e,a,b):
    diff=a-b
    v=diff.mean(1)
    rng=np.random.default_rng(2026122500+e)
    n=diff.shape[1]
    draws=diff[rng.integers(0,3,(4000,3,1)),rng.integers(0,n,(4000,1,n))]
    lo,hi=np.quantile(draws.mean((1,2)),[.025,.975])
    cutoff=1 if e==114 else 5
    label='후속 후보' if v.mean()>=cutoff and lo>0 and (v>0).all() else '실용 기각' if hi<cutoff else '보류'
    return label,f'{v.mean():+.4f} [95% {lo:+.4f}, {hi:+.4f}] · 시드별 '+', '.join(f'{x:+.4f}' for x in v)
def build(e):
    validate(e)
    es,n,k,h,methods,trained,main,base,title=settings(e)
    tag='E'+str(e)
    rows=list(jobs(e))
    intro=f'학습 42·43·44, 평가 {es}, ID와 OOD 각 {n}과제, K={k} H={h}. 회차 간 전체 공개 전이 이력 유지. 비용과 위반율 미정의. 기존 E{parent(e,base)} 대조군은 원본 해시 및 과제 대조 후 재사용.'
    metric='순차 도달 수' if e==114 else '회차 성공률(%p)'
    lines=[f'# {tag} · {title} 제어 진단','',intro,'',f'[전 회차와 시드]({tag}/episodes.md) · [대응 비교]({tag}/paired.md) · [학습]({tag}/training.md) · [실행 전 보완]({tag}/extra.md)','']
    ep=['# 전 회차',intro,'','|분할|방법|시드|회차|Return|누적 Return|도달 수 또는 준비 %|성공 %|누적 회차 성공 %|한 번 이상 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    pairs=['# 대응 비교',intro,'',f'시드 순서 42,43,44. 같은 목표열과 초기 상태에서 과제별 차이를 짝짓고 시드와 과제를 따로 복원추출한 4천회 구간. 주대조 외 탐색적. 단위는 {metric}.','']
    tr=['# 학습 비용','기존 모델 평가는 추가 학습 없음. Hierarchy는 E91 BC 225,000개 제안 명령 4,000회 사전학습 제어기를 재사용한다.' if e==115 else '정답 학습 두 군은 최초 초기화에서 입력 너비 오류로 첫 업데이트 전 중단 후 20차원으로 수정, 재실행. [기록](attempts.txt).','',
        '|방법|시드|업데이트|라벨|신규 전이|초|마지막 손실|','|---|---|---:|---:|---:|---:|---:|']
    for m,s in product(trained,SEEDS):
        r=trainrows(e,s,m)[-1]
        tr.append(f"|{m}|{s}|4000|{r['train/labels']}|{r['train/fresh_steps']}|{r['train/seconds']:.2f}|{r['train/loss']:.6f}|")
    header='순차 도달 수' if e==114 else '밀기 자세 진입 %'
    lines.extend([f'|분할|방법|누적 Return|{header}|회차 성공 %|1회 이상 %|1회차 성공 %|','|---|---|---:|---:|---:|---:|---:|'])
    diag=[]
    for sp in SPLITS:
        by={}
        for m in methods:
            ds=[read(e,s,m,sp) for s in SEEDS]
            def arr(key):return np.stack([d[key] for d in ds])
            r,y=arr('reward'),arr('success')*100.
            z=arr('progress') if e==114 else arr('ready')*100 if 'ready' in ds[0] else None
            by[m]=((z if e==114 else y).mean(-1),r.sum(-1),y.mean(-1))
            aux='—' if z is None else f'{z.mean():.4f}'
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{aux}|{y.mean():.3f}|{y.any(-1).mean()*100:.3f}|{y[:,:,0].mean():.3f}|')
            if e==115 and z is not None:
                diag.append(f"- {sp} {m} · XY {100*arr('aligned').mean():.2f}% · 준비 {z.mean():.2f}% · 전문가 {100*arr('share').mean():.2f}% · 평균 전환 {arr('switches').mean():.2f}회")
            for s,ix in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(k):
                    aux='—' if z is None else f'{z[ix,...,j].mean():.4f}'
                    ep.append(f'|{sp}|{m}|{s}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,:j+1].sum(-1).mean():.4f}|{aux}|{y[ix,...,j].mean():.3f}|{y[ix,...,:j+1].mean():.3f}|{100*y[ix,...,:j+1].any(-1).mean():.3f}|')
        extra=[('Truth'+v,v+('' if v=='Point' else '1')+'Full') for v in ('Point','Gaussian','FM')] + [('Truth'+v,'Shuffle'+v) for v in ('Point','Gaussian','FM')]+[('TrainCurrent','TrainTruth'),('TrainTruth','TruthFM')] if e==114 else [(v,'Replay') for v in PUSH if v!='Replay']
        for m,b in dict.fromkeys([(main,base),*extra,*[(m,b) for m in methods[2:] for b in old[:2]]]):
            label,txt=contrast(e,by[m][0],by[b][0])
            dr,dy=[np.mean(a-c) for a,c in zip(by[m][1:],by[b][1:])]
            pairs.append(f'- {sp} {m} − {b} · {txt} · ΔReturn {dr:+.4f} · Δ성공 {dy:+.3f}%p')
            if sp=='OOD' and (m,b)==(main,base):
                verdict=label
                lines[3:3]=['',f'**원판정 {label}** · OOD {m} − {b} {metric} {txt}. 학습 시드 3개.']
    if e==114:
        lines+=['','Truth는 정답 10쌍을 기존 정책에 주입, Shuffle은 다른 과제의 정답 열을 주입. TrainTruth는 전체 정답 열, TrainCurrent는 진행도에 맞는 정답 한 쌍을 10회 반복해 같은 구조로 훈련·평가했다. Expert는 특권 참조 1개다. OOD는 원판 안 외곽 고리다. 마지막 도달 이후에도 보상을 계속 합산한다.']
    else:
        lines+=['','ExpertApproach는 접근·하강, ExpertLower는 하강만 공개 자세로 개입한다. ExpertPush는 준비 상태에서만 실제 목표를 사용한다. Replay는 동일 엔진으로 기존 ASTEROID를 재평가했다. BCFM과 SawyerTruth는 E91에서 재사용했다. Hierarchy는 별도 목표 지도와 E91 BC를 사용한다. 밀기 자세 진입은 접촉을 의미하지 않는다. [원본 대비 점검](E115/preflight.json)','']+diag
    for name,content in [('episodes',ep),('paired',pairs),('training',tr)]:
        (out(e)/(name+'.md')).write_text('\n'.join(content)+'\n')
    report(tag,lines,verdict,[raw(parent(e,m),s,m,sp) for m,s,sp in product(methods,SEEDS,SPLITS)],lambda:rows)
if __name__=='__main__':
    e=int(sys.argv[1])
    if sys.argv[2:]==['upload']:
        from e40_stream import main
        main(lambda:jobs(e,True))
    else:build(e)
