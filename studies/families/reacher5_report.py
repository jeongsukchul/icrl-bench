"""E118 paired progress verification, method and seed reports, local logging."""
from reacher5 import *
from shape_publish import package,report
from results import curves
from commit_report import metrics
from functools import lru_cache
from itertools import product
from pathlib import Path

arms=[m for b in METHODS+TRAIN+JOBS[7:] for m in outputs(b)]
models=arms[:7]+['Fit'+b+'Full' for b in ('Point','Gaussian','FM')]
h=json.loads((D/'preflight.json').read_text())['h']

@lru_cache(None)
def load(s,m,sp):
    with np.load(raw(E,s,m,sp)) as f:d=dict(f)
    assert d['seed']==s and d['split']==sp and d['method']==m and d['eval_seed']==ES and d['protocol']==digest(SPEC)
    assert d['world'].shape==(256,5,2) and d['starts'].shape==(256,3,2)
    r=np.linalg.norm(d['world'],axis=-1)
    assert (r<=.195001).all() and (sp!='OOD' or (r>=.149999).all())
    for k in ['reward','length','success','progress']:
        assert d[k].shape==(256,3) and np.isfinite(d[k]).all()
    assert (d['length']==h).all() and ((d['progress']>=0)&(d['progress']<=5)).all()
    np.testing.assert_array_equal(d['success'],d['progress']==5)
    np.testing.assert_allclose(d['reward'],d['bonus']-d['effort'],atol=1e-7)
    slots=d['slots'].reshape(256,3,h)
    assert np.all(slots[:,:,0]==0) and np.isin(np.diff(slots,axis=-1),[0,1]).all()
    assert np.isin(d['progress']-slots[:,:,-1],[0,1]).all()
    np.testing.assert_array_equal((slots==5).sum(-1),d['after'])
    assert (d['post']>=-1e-7).all() and np.all(d['post']<=d['after']+1e-6)
    assert np.isfinite(d['estimates']).all()
    return d

def trainrows(s,m):
    p=modeldir(E,s)/(m+'.json')
    a=json.loads(p.read_text())
    assert a['sha']==digest(p.with_suffix('.msgpack')) and a['protocol']==digest(SPEC)
    last=a['rows'][-1]
    assert last['train/updates']==(2000 if m.startswith('Fit') else 4000)
    assert last['train/labels']==(96*h if m=='ASTEROIDFull' else 512*3*h)
    assert last['train/fresh_steps']==(192*h if m=='ASTEROIDFull' else 0)
    return a['rows']

def jobs(missing=False):
    for s in SEEDS:
        for typ,names in [('eval',arms),('train',models)]:
            for m in names:
                if typ=='train':
                    if missing and not (modeldir(E,s)/(m+'.json')).exists():continue
                    rows=trainrows(s,m)
                else:
                    if missing and not all(raw(E,s,m,sp).exists() for sp in SPLITS):continue
                    rows=[{} for _ in range(3)]
                    for sp in SPLITS:
                        d=load(s,m,sp)
                        cv=curves(metrics(d))
                        cv['mean_goals']=d['progress'].mean(0)
                        for field in ('bonus','effort','post','after'):cv[field]=d[field].mean(0)
                        for i,row in enumerate(rows):
                            row[sp+'/episode']=i+1
                            row.update({sp+'/'+key:float(v[i]) for key,v in cv.items()})
                meta,_=package('E118','Reacher5 ordered progress','ShiftFM',m,s,rows,
                    environment='Reacher5',evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),
                    eval_seed=ES,K=3,H=h,trials_per_split=256,retained_history=True,
                    required_baselines=['DPT','ASTEROID'],context_length=3*h)
                meta['job_type']=typ
                if typ=='train':meta['id']+='train'
                meta['tags']+=['full-history','code-intervention','ordered-goals']
                meta['config'].update(comparison_suite='Reacher5-E118',comparison_variable='code_intervention',
                    training_budget='estimator 2000, policy 4000, batch 64',updates=rows[-1].get('train/updates',0))
                if missing and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
                yield meta,rows

if __name__=='__main__' and sys.argv[1:]==['upload']:
    from e40_stream import main
    main(lambda:jobs(True))

def verdict(d,lo,hi,guard):
    if hi<.3:return '실용 기각'
    if d.mean()>=.3 and lo>0 and (d>0).all() and guard:return '후속 후보'
    return '보류'

def build():
    check()
    assert verdict(np.array([.3,.31,.32]),.1,.4,True)=='후속 후보'
    assert verdict(np.zeros(3),-.1,.30,False)=='보류'
    assert verdict(np.zeros(3),-.1,.29,False)=='실용 기각'
    rows=list(jobs())
    assert len(rows)==81 and len(arms)==17
    intro=f'학습 42·43·44, 평가 {ES}, ID와 OOD 각 256개 목표열, K=3 H={h}. 회차 간 완료된 공개 전이를 전부 유지한다. 비용과 위반율은 미정의. OOD는 같은 원판 내부 외곽 고리다.'
    lines=['# E118 · 독립 Reacher5','',intro,'','[회차와 시드](E118/episodes.md) · [목표별 도달률](E118/goals.md) · [학습량](E118/training.md) · [대응 비교](E118/paired.md) · [보상 분해](E118/rewards.md) · [추정 오차](E118/errors.md) · [재방문 분석](E118/revisit.md) · [설계](E118/registered.md)',
           '','Full은 각자 학습한 정책이다. Current·Shift·Zero는 동일한 TrainCurrent에 현재 순번, 다음 순번, 영벡터를 제공한다. All은 TrainTruth에 전체 추정열을 제공한다. TrainTruth와 TrainCurrent 자체는 정답을 쓰는 특권 참조다.','',
           '|분할|방법|누적 Return|평균 순차 도달 수|회차 완주 %|1회 이상 완주 %|','|---|---|---:|---:|---:|---:|']
    ep=['# 회차별 결과',intro,'','|분할|방법|시드|회차|Return|누적 Return|도달 수|완주 %|누적 완주율 %|1회 이상 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    gs=['# 순서별 도달률 %',intro,'','|분할|방법|시드|회차|1|2|3|4|5|','|---|---|---|---|'+'---:|'*5]
    tr=['# 훈련량','학습 시간에는 단계별 수집을 포함하고 공통 자료 생성을 제외한다. ASTEROID는 재수집 및 라벨 수가 다르다.','',
        '|시드|방법|업데이트|후보 라벨|신규 전이|초|최종 손실|','|---|---|---:|---:|---:|---:|---:|']
    rw=['# 누적 보상 분해',intro,'도달 순간까지 근접 보상 + 완주 다음 스텝부터의 근접 보상 − 전체 행동 차감 = 누적 Return. 완주까지는 미완주 회차의 모든 보상을 포함한다.','',
        '|분할|방법|시드|완주까지|완주 후|행동 차감|Return|완주 후 스텝|','|---|---|---|---:|---:|---:|---:|---:|']
    err=['# 방문한 상태의 추정 오차',intro,'완주 후 제외. 각 회차의 행동 직전 전체 추정열에서 현재 순번을 읽고 실제 좌표와의 유클리드 거리를 쟀다. Shift도 적용 전 현재 순번으로 평가했다. 오래 머무른 목표에 가중치가 높다.','',
        '|분할|방법|회차|행동 수|평균 m|0.05m 내 %|원점 가정 m|','|---|---|---:|---:|---:|---:|---:|']
    paired=['# 주대조 및 보조 비교',intro,'시드와 목표열을 독립적으로 복원 추출하되 짝을 유지한다. 4천회 95% 구간. 보조 대조 다중비교 미보정.','',
        '|분할|방법|기준|Δ도달|구간|시드별 Δ도달|ΔReturn|Δ완주 %p|','|---|---|---|---:|---|---|---:|---:|']
    for s,m in product(SEEDS,models):
        last=trainrows(s,m)[-1]
        tr.append(f"|{s}|{m}|{last['train/updates']}|{last['train/labels']}|{last['train/fresh_steps']}|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
    rng=np.random.default_rng(2026122618)
    si=rng.integers(0,3,(4000,3,1))
    wi=rng.integers(0,256,(4000,1,256))
    def ci(d):return np.quantile(d[si,wi].mean((1,2)),[.025,.975])
    def seeds(v):return ', '.join(f'{x:+.4f}' for x in v.mean(1))
    for sp in SPLITS:
        ref=load(42,arms[0],sp)
        values={}
        for m in arms:
            data=[load(s,m,sp) for s in SEEDS]
            for d in data:
                for key in ('world','starts'):np.testing.assert_array_equal(d[key],ref[key])
            r,p,y,bo,po,ef,af=[np.stack([d[k] for d in data]) for k in ('reward','progress','success','bonus','post','effort','after')]
            values[m]=np.stack([p.mean(-1),r.sum(-1),100*y.mean(-1)])
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{p.mean():.4f}|{100*y.mean():.3f}|{100*y.any(-1).mean():.3f}|')
            if data[0]['estimates'].size and m!='Zero':
                coords=[]
                for s,d in zip(SEEDS,data):
                    slot=d['slots']
                    ix=np.arange(256)[:,None]
                    goal=d['world'][ix,slot.clip(max=4)]
                    z=d['estimates'].reshape(256,900,5,2)[ix,np.arange(900)[None],slot.clip(max=4)]*.195
                    err1=np.linalg.norm(z-goal,axis=-1)
                    coords.append(np.stack([slot,err1,np.linalg.norm(goal,axis=-1)]).reshape(3,256,3,h))
                    if m.startswith(('Shift','All','Current')):
                        kind=m.removeprefix('Shift').removeprefix('All').removeprefix('Current')
                        np.testing.assert_allclose(d['estimates'][:,0],load(s,'Current'+kind,sp)['estimates'][:,0],atol=1e-5)
                sl,er,base=np.concatenate(coords,axis=1)
                for j in range(3):
                    mask=sl[:,j]<5
                    x=er[:,j][mask]
                    err.append(f'|{sp}|{m}|{j+1}|{len(x)}|{x.mean():.5f}|{100*(x<.05).mean():.3f}|{base[:,j][mask].mean():.5f}|')
            for s,ix in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                rw.append(f'|{sp}|{m}|{s}|'+''.join(f'{v[ix].sum(-1).mean():.5f}|' for v in (bo-po,po,ef,r,af)))
                for j in range(3):
                    ep.append(f'|{sp}|{m}|{s}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,:j+1].sum(-1).mean():.4f}|{p[ix,...,j].mean():.4f}|{100*y[ix,...,j].mean():.3f}|{100*y[ix,...,:j+1].mean():.3f}|{100*y[ix,...,:j+1].any(-1).mean():.3f}|')
                    gs.append(f'|{sp}|{m}|{s}|{j+1}|'+''.join(f'{100*(p[ix,...,j]>=v).mean():.3f}|' for v in range(1,6)))
        for a in ['Current','All','Shift','Full']:
            values[a]=np.mean([values[a+k] for k in KINDS] if a!='Full' else [values[m] for m in arms[2:5]],axis=0)
        pairs=[('Current',a) for a in ('Shift','All','Full','Zero')]+[('Current'+k,b) for k,f in zip(KINDS,['FM1Full','Gaussian1Full','PointFull']) for b in ('Shift'+k,'All'+k,f,'Zero')]+[('FM1Full','Gaussian1Full'),('CurrentFM','CurrentGaussian'),('TrainCurrent','TrainTruth')]
        for a,b in pairs+[(a,b) for a in arms for b in arms[:2] if b!=a]:
            dp,dr,ds=values[a]-values[b]
            l,u=ci(dp)
            paired.append(f'|{sp}|{a}|{b}|{dp.mean():+.4f}|[{l:+.4f}, {u:+.4f}]|{seeds(dp)}|{dr.mean():+.4f}|{ds.mean():+.4f}|')
        if sp=='ID':id_delta=(values['Current']-values['Full'])[0].mean()
    d=(values['Current']-values['Shift'])[0]
    num=sum((values['Current'+k]-values['Shift'+k])[0].mean()>0 for k in KINDS)
    extra=bool(num>=2 and id_delta>=-.3 and all((values['Current']-values[b])[0].mean()>=.3 for b in ['All','Full']))
    broader=all(np.all((values['Current']-values[b])[1:].mean((1,2))>0) for b in ['Shift','Full'])
    lo,hi=ci(d)
    result=verdict(d.mean(1),lo,hi,extra)
    lines[3:3]=['',f"**원판정 {result}** · OOD Current−Shift 평균 도달 수 {d.mean():+.4f}, 95% 교차 구간 [{lo:+.4f}, {hi:+.4f}], 시드별 {seeds(d)}. 문턱 +0.3. 추가 도달 조건 {['미충족','충족'][extra]}, Return과 완주 동반 개선 조건 {['미충족','충족'][broader]}. ID Current−Full {id_delta:+.4f}. 3시드 탐색적 결과다."]
    lines+=['','세 추정기 동일 가중 평균의 차이다. 표본은 매 스텝 하나씩 사용했다.','']+[v for v in paired if '|Current|' in v]
    lines[-8:-8]=paired[4:6]
    lines+=['','ASTEROID는 수집 방식과 라벨 수가 다르다. 로컬 W&B에서 config.experiment_id=E118, job_type=eval, config.method로 그룹화하고 ID/episode, OOD/episode별 mean_goals, cumulative_return, mean_success, bonus, effort, post를 본다.']
    for name,t in [('episodes',ep),('goals',gs),('training',tr),('paired',paired),('rewards',rw),('errors',err)]:
        (D/(name+'.md')).write_text('\n'.join(t)+'\n')
    files=[Path(__file__).parent/v for v in ('reacher5_revisit.py','test_reacher5.py','reacher5.py','reacher5_report.py','reacher5_queue.py','prefix_physics.py','prefix_model.py','prefix_run.py','prefix_reach.c')]
    files+=[modeldir(E,s)/(m+'.msgpack') for s,m in product(SEEDS,models)]
    write(D/'sources.json',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
    report('E118',lines,result,[raw(E,s,m,sp) for s,m,sp in product(SEEDS,arms,SPLITS)],lambda:rows)

if __name__=='__main__' and len(sys.argv)==1:build()
