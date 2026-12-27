"""E113 paired progress verification, method and seed reports, local logging."""
from reacher10 import *
from shape_publish import package,report
from results import curves
from commit_report import metrics
from functools import lru_cache
from itertools import product
from pathlib import Path

arms=[b+'Full' for b in METHODS]
models=arms+['Fit'+b+'Full' for b in ('Point','Gaussian','FM')]
h=json.loads((D/'preflight.json').read_text())['h']

@lru_cache(None)
def load(s,m,sp):
    with np.load(raw(E,s,m,sp)) as f:d=dict(f)
    assert d['seed']==s and d['split']==sp and d['method']==m and d['eval_seed']==ES and d['protocol']==digest(SPEC)
    assert d['world'].shape==(256,10,2) and d['starts'].shape==(256,3,2)
    r=np.linalg.norm(d['world'],axis=-1)
    assert (r<=.195001).all() and (sp!='OOD' or (r>=.149999).all())
    for k in ['reward','length','success','progress']:
        assert d[k].shape==(256,3) and np.isfinite(d[k]).all()
    assert (d['length']==h).all() and ((d['progress']>=0)&(d['progress']<=10)).all()
    np.testing.assert_array_equal(d['success'],d['progress']==10)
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
                        for i,row in enumerate(rows):
                            row[sp+'/episode']=i+1
                            row.update({sp+'/'+key:float(v[i]) for key,v in cv.items()})
                meta,_=package('E113','Reacher10 ordered progress','Gaussian1Full',m,s,rows,
                    environment='Reacher10',evaluation_protocol=SPEC.name,protocol_sha=digest(SPEC),
                    eval_seed=ES,K=3,H=h,trials_per_split=256,retained_history=True,
                    required_baselines=['DPT','ASTEROID'],context_length=3*h)
                meta['job_type']=typ
                if typ=='train':meta['id']+='train'
                meta['tags']+=['full-history','compare-fm-gaussian','ordered-goals']
                meta['config'].update(comparison_suite='Reacher10-E113',comparison_variable='method',
                    training_budget='estimator 2000, policy 4000, batch 64',updates=rows[-1].get('train/updates',0))
                if missing and (ROOT/'reports/wandb'/(meta['id']+'.json')).exists():continue
                yield meta,rows

def verdict(d,lo,hi):
    if d.mean()>=.3 and lo>0 and (d>0).all():return '후속 후보'
    return '실용 기각' if hi<.3 else '보류'

def build():
    check()
    assert verdict(np.array([.3,.31,.32]),.1,.4)=='후속 후보'
    assert verdict(np.zeros(3),-.1,.30)=='보류' and verdict(np.zeros(3),-.1,.29)=='실용 기각'
    rows=list(jobs())
    assert len(rows)==39
    intro=f'학습 42·43·44, 평가 {ES}, ID와 OOD 각 256개 목표열, K=3 H={h}. 회차 사이에 완료 전이 이력 유지. 비용과 예산 미정의. 10개를 순서대로 모두 방문해야 완주다.'
    lines=['# E113 · Reacher10 전체 이력','',intro,'','[회차와 시드별 적응](E113/episodes.md) · [목표별 도달률](E113/goals.md) · [학습량](E113/training.md) · [설계](E113/registered.md)',
           '','|분할|방법|누적 Return|평균 도달 수|회차 완주 %|1회 이상 완주 %|','|---|---|---:|---:|---:|---:|']
    ep=['# 회차별 결과',intro,'','|분할|방법|시드|회차|Return|누적 Return|도달 수|완주 %|누적 완주율 %|1회 이상 %|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    gs=['# 순서별 도달률 %',intro,'','|분할|방법|시드|회차|'+'|'.join(map(str,range(1,11)))+'|','|---|---|---|---|'+'---:|'*10]
    tr=['# 훈련량','회차 단계별 수집 시간은 학습 시간에 포함된다. 공통 이력 자료 생성 시간은 제외한다.','',
        '|시드|방법|업데이트|후보 라벨|신규 전이|초|최종 손실|','|---|---|---:|---:|---:|---:|---:|']
    for s,m in product(SEEDS,models):
        last=trainrows(s,m)[-1]
        tr.append(f"|{s}|{m}|{last['train/updates']}|{last['train/labels']}|{last['train/fresh_steps']}|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
    gaps=[]
    for sp in SPLITS:
        ref=load(42,arms[0],sp)
        values={}
        for m in arms:
            data=[load(s,m,sp) for s in SEEDS]
            for d in data:
                for key in ('world','starts'):np.testing.assert_array_equal(d[key],ref[key])
            r,p,y=[np.stack([d[k] for d in data]) for k in ('reward','progress','success')]
            values[m]=(p.mean(-1),r.sum(-1),100*y.mean(-1))
            lines.append(f'|{sp}|{m}|{r.sum(-1).mean():.4f}|{p.mean():.4f}|{100*y.mean():.3f}|{100*y.any(-1).mean():.3f}|')
            for s,ix in [('평균',slice(None)),*zip(SEEDS,range(3))]:
                for j in range(3):
                    ep.append(f'|{sp}|{m}|{s}|{j+1}|{r[ix,...,j].mean():.4f}|{r[ix,...,:j+1].sum(-1).mean():.4f}|{p[ix,...,j].mean():.4f}|{100*y[ix,...,j].mean():.3f}|{100*y[ix,...,:j+1].mean():.3f}|{100*y[ix,...,:j+1].any(-1).mean():.3f}|')
                    gs.append(f'|{sp}|{m}|{s}|{j+1}|'+''.join(f'{100*(p[ix,...,j]>=v).mean():.3f}|' for v in range(1,11)))
        for b in arms[:-1]:
            dp,dr,ds=[a-c for a,c in zip(values['FM1Full'],values[b])]
            gaps.append(f"- {sp} FM1Full − {b} · 도달 {dp.mean():+.4f} · ΔReturn {dr.mean():+.4f} · 완주 {ds.mean():+.4f}%p · 시드별 도달 차이 "+', '.join(f'{v:+.4f}' for v in dp.mean(1)))
    rng=np.random.default_rng(ES)
    si=rng.integers(0,3,(4000,3,1))
    wi=rng.integers(0,256,(4000,1,256))
    lo,hi=np.quantile(dp[si,wi].mean((1,2)),[.025,.975])
    result=verdict(dp.mean(1),lo,hi)
    lines[3:3]=[f'**원판정 {result}** · OOD FM1Full − Gaussian1Full 회차 평균 순차 도달 수 {dp.mean():+.4f}, 시드와 과제 교차 4천회 재표집 95% [{lo:+.4f}, {hi:+.4f}], 문턱 +0.3. 학습 시드가 셋뿐인 탐색 결과다.','']
    lines+=['']+gaps
    if max(v[2].mean() for v in values.values())<1:lines+=['','모든 방법의 OOD 완주율이 1% 미만이므로 완주 순위 판단은 보류한다.']
    lines+=['','특권 전문가의 훈련 64열 첫 회차 사전 점검과 Student의 평가 표본은 다르다. Full 정책은 이력도 직접 사용한다. ASTEROID는 Student 재수집을 포함한 별도 자료 조건이다.',
            '로컬 W&B에서 config.experiment_id=E113, job_type=eval, config.method로 그룹화하고 ID/episode, OOD/episode별 mean_goals, cumulative_return, mean_success를 본다.']
    for name,t in [('episodes',ep),('goals',gs),('training',tr)]:(D/(name+'.md')).write_text('\n'.join(t)+'\n')
    report('E113',lines,result,[raw(E,s,m,sp) for s,m,sp in product(SEEDS,arms,SPLITS)],lambda:rows)

if __name__=='__main__':
    if sys.argv[1:] == ['upload']:
        from e40_stream import main
        main(lambda:jobs(True))
    else:build()
