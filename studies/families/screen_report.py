"""Reconstruct paired task contrasts and all episode prefixes from raw rollouts."""
from screen_spec import *
from results import curves,csvout,rid
from shape_publish import package,report
import sys,json,csv

def fitfile(e,s):return ROOT/f'raw/E{e}-{s}-fit.json'
def jobs_screen(e):
    name,n,k,h=TASKS[e]
    def job(s,m,rows,kind):
        b='Base' if e==71 else 'Offline'
        meta,_=package(f'E{e}',name+' transfer',b,m,s,rows,eval_seed=es(e),K=k,H=h,tasks_per_split=n)
        meta.update(job_type=kind,id=rid(f'E{e}',kind+m,s))
        meta['tags'].extend(['transfer-screen','compare-fm-gaussian'])
        meta['config'].update(comparison_suite='transfer-screen-1220',comparison_variable='code_intervention' if e==71 else 'plan_distillation',
            training_budget='frozen' if e==71 else '512 maps, 1500 estimator, 1000 adapter when used',
            updates=rows[-1].get('update',0))
        return meta,rows
    rows=list(csv.DictReader((out(e)/'seeds.csv').open()))
    for s in SEEDS:
        for m in methods(e):
            r=[{'episode':int(a['k']),**{a['split']+'/'+key:float(v) for key,v in a.items()
                if key not in ('method','seed','split','k') and v!=''}} for a in rows if a['method']==m and int(a['seed'])==s]
            yield job(s,m,[{**u,**v} for u,v in zip(r[:k],r[k:])],'eval')
        if e!=71:
            j=json.loads(fitfile(e,s).read_text())
            for m,r in j['logs'].items():yield job(s,m,[dict(row,offline_steps=j['offline']) for row in r],'train')

def main(e):
    check(e)
    title,n,k,h=TASKS[e]
    root=out(e)
    files=[];raw={};seedrows=[];episodes=[];diagnostics=[];configs={};summary=[]
    for s in SEEDS:
        if e!=71:
            f=fitfile(e,s);files.append(f)
            cfg=json.loads(f.read_text())
            for name,digest in cfg['sha'].items():assert sha(ROOT/f'raw/E{e}-{s}'/name)==digest
            assert len(cfg['logs'])==12 and all(v[-1]['update']==(1500 if a in ('Direct','Point',*models) else 1000) for a,v in cfg['logs'].items())
            configs[s]=cfg['offline']
            for a,v in cfg['logs'].items():
                if a.endswith(('Both','OnPolicy')):configs[a+str(s)]=v[-1]['steps']
    null=100*peaks(np.random.default_rng(es(e)).normal(size=(10000,32)).astype('f')).mean()
    for sp in SPLITS:
        ref=None
        for m in methods(e):
            rows=[]
            for s in SEEDS:
                f=path(e,s,m,sp);files.append(f)
                with np.load(f) as z:
                    assert int(z['seed'])==s and str(z['split'])==sp and int(z['eval_seed'])==es(e) and str(z['spec'])==sha(SPEC)
                    if ref is None:ref=z['ids']
                    np.testing.assert_array_equal(ref,z['ids'])
                    y=z['success'].astype(float);r=z['reward']
                    assert y.shape==r.shape==(n,k) and np.isfinite(r).all() and (z['length']<=h).all()
                    hit=np.maximum.accumulate(y,axis=1)
                    if e==71 and not m.endswith('Base') or m.endswith('Hold'):
                        b=m[:-4]+'Base' if e!=71 else m[:-len(next(x for x in ['True','Clear','Swap'] if m.endswith(x)))]+'Base'
                        prior=raw[sp,b][SEEDS.index(s)]
                        np.testing.assert_array_equal(hit*100,prior['discovered'])
                    v={'return':r,'success':100*y,'discovered':100*hit,'opportunity':np.c_[np.zeros(n),hit[:,:-1]],'miss':hit-y}
                    if e==75:
                        assert int(z['budget'])==0
                        v.update(cost=z['cost'],violation=100.*(z['cost']>0))
                    if 'aenergy' in z:
                        for key in ['teacherenergy','aenergy','diff','refdiff','zenergy']:v[key]=z[key]
                        for key,to in [('projection','zpeaks'),('aprojection','apeaks')]:
                            v[to]=100*peaks(z[key])
                        assert all(np.isfinite(x).all() for x in v.values())
                    rows.append(v)
                    cur=curves(v)
                    for i in range(k):
                        seedrows.append(dict(method=m,split=sp,seed=s,k=i+1,**{key:x[i] for key,x in cur.items()}))
            raw[sp,m]=rows
            v={key:np.concatenate([d[key] for d in rows]) for key in rows[0]}
            cur=curves(v)
            for i in range(k):
                episodes.append(dict(method=m,split=sp,k=i+1,**{key:x[i] for key,x in cur.items()}))
            post=1-v['miss'].sum()/max(1,v['opportunity'].sum())
            summary.append(dict(split=sp,method=m,R=rmean(v['return']),C=v['cost'].mean() if e==75 else None,
                V=v['violation'].mean() if e==75 else None,D=v['discovered'][:,-1].mean(),S=v['success'].mean(),
                ceiling=rmean(v['discovered'])/100,miss=rmean(v['miss']),post=post*100 if v['opportunity'].sum() else None))
            if 'zpeaks' in v:
                diagnostics.append(dict(split=sp,method=m,zpeaks=v['zpeaks'].mean(),apeaks=v['apeaks'].mean(),
                    zenergy=v['zenergy'].mean(),ref=v['teacherenergy'].mean(),student=v['aenergy'].mean(),
                    ratio=100*v['aenergy'].mean()/max(1e-12,v['teacherenergy'].mean()),refdiff=100*v['refdiff'].mean(),diff=100*v['diff'].mean()))
    for filename,rs in [('seeds',seedrows),('episodes',episodes),('diagnostics',diagnostics),('summary',summary)]:
        keys=dict.fromkeys(key for a in rs for key in a)
        csvout(root/(filename+'.csv'),[{**keys,**a} for a in rs])
    decision=[];pairs=[]
    for a in models:
        u,b=(a+'True',a+'Base') if e==71 else (a+'RelationBase',a+'OfflineBase')
        def delta(sp,key):
            return np.stack([x[key]-y[key] for x,y in zip(raw[sp,u],raw[sp,b])]).mean(-1)
        dif=delta('OOD','success')
        lo,hi=np.quantile(dif.mean(0)[np.random.default_rng(es(e)).integers(n,size=(2000,n))].mean(1),[.025,.975])
        d=dif.mean();di=delta('ID','success').mean()
        safe=max(delta(sp,'violation').mean() for sp in SPLITS) if e==75 else 0
        ok=d>=3 and lo>0 and (dif.mean(1)>0).sum()>=2 and di>=-2 and safe<=1
        label='후속 후보' if ok else '실용 기각' if hi<3 else '보류'
        if e!=71 and min(x['S'] for x in summary if x['method']=='True')<50:label='보류 · 제어 한계'
        decision.append(a+' '+label)
        pairs.append(f"|{u} − {b}|{di:+.2f}|{d:+.2f} [{lo:+.2f}, {hi:+.2f}]|{', '.join(f'{v:+.2f}' for v in dif.mean(1))}|{fmt(safe) if e==75 else '—'}|{label}|")
    verdict=' · '.join(decision)
    lines=[f'# E{e} · {title} · {verdict}','','탐색적 선별. 3시드 평균 후 과제별 paired bootstrap 2,000회. 다중 비교 미보정.',
           f'학습 42·43·44, 평가 {es(e)}, ID/OOD 각 {n}개, K={k}, H={h}. 회차 간 이력 유지'+(' (Clear는 첫 성공 다음부터 과거 삭제).' if e==71 else '.'),
           ('벽 충돌 시 Cost 1, 회차마다 예산 0.' if e==75 else '별도 안전 Cost 및 예산 없음.'),
           f'[전 회차](E{e}/episodes.md) · [CSV](E{e}/episodes.csv) · [시드별](E{e}/seeds.csv) · [진단](E{e}/diagnostics.csv) · [실행 전 보완](../../../../research/protocols/20261220_transfer_checks.md)',
           '', '|주대조 · 성공 회차율 %p|ID|OOD [95%]|OOD 시드 순|최대 위반 증가 %p|판정|','|---|---:|---:|---|---:|---|',*pairs,'',
           {71:'E53 고정. True는 성공 후 같은 규칙 Teacher 코드, Swap은 다른 규칙 코드, Clear는 이전 회차 이력 제거. Actor 간 코드 정합은 미보장. ID 1–2개 규칙, OOD 3개. 첫 성공까지 행동 일치 검산.',
            72:'AMAGO 6×6. BFS 최단 경로 16 이하로 제한. OOD는 무동작 15%와 재시도. 실제 경로 행위는 명령별 argmax.',
            73:'MAMBA Reacher 2 목표. OOD는 학습 지지집합 내부의 외곽 고리. 마지막 목표까지 도달해야 완주.',
            74:'MAMBA Reacher 3 목표. OOD는 학습 지지집합 내부의 외곽 고리. 마지막 목표까지 도달해야 완주.',
            75:'별도 2D 통로 과제. 세 통로 중 하나 개방. OOD는 시작 위치 범위 확대와 이동 계수 감소. 기존 DarkPoint와 직접 비교하지 않는다.'}[e]]
    if e!=71:
        lines+=['','공개 회차 요약에 자기 계획을 포함한다. 저수준 제어기 고정. Direct와 Point는 같은 결정론적 지도 목적의 다른 초기화. Frozen은 추정 계획 그대로, Offline은 MSE, Relation은 변화량 보존 가중치 5, OnPolicy는 직접 수집, Both는 결합. Hold는 첫 완주의 초기 잡음만 유지한다.',
        '512과제, 배치 64, 추정기 1500회, 정책 1000회. [환경 전이 수](E'+str(e)+'/steps.json).']
        (root/'steps.json').write_text(json.dumps(configs,indent=2))
    lines+=['','상한은 최초 완주 회차부터 항상 성공할 때의 성공 횟수다. XLand·Reacher는 Return과 성공 횟수가 다르다. 이후 성공률은 첫 완주 다음부터 기회 수로 가중한다.','','|구분|방법|누적 Return|평균 Cost|위반 %|발견 %|성공 %|성공 횟수 상한|이후 실패 수|이후 성공 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in summary:lines.append('|'+ '|'.join(fmt(z) for z in x.values())+'|')
    lines+=['',f'같은 공개 이력에서 32표본. 첫 좌표 KDE 복수 봉우리, 정규 귀무 기준 {null:.2f}%. 실제 posterior 봉우리 수와 구분한다. 유지율은 행동 차이 에너지 합의 비율이며 100%를 넘을 수 있다.',
            ('XLand의 Base 회차 시작에서 행동 확률벡터와 argmax를 비교한다.' if e==71 else '공통 무작위 계획 이력에서 고수준 계획을 비교한다. 불일치는 첫 명령, 첫 목표 방향 8분할 또는 선택 통로 기준. 저수준 행동은 미측정. Hold도 동일한 정책을 쓴다.'),
            '','|구분|방법|z 복수 %|행동 복수 %|z 에너지|Teacher|Student|유지 %|Teacher 불일치 %|Student 불일치 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    if e!=71:
        lines=[line.replace('|Teacher|Student|유지 %|Teacher 불일치 %|Student 불일치 %|','|원본 계획|출력 계획|유지 %|원본 불일치 %|출력 불일치 %|') for line in lines]
    for x in diagnostics:lines.append('|'+ '|'.join(fmt(z,5) for z in x.values())+'|')
    ep=['# 전 회차 · 위반율은 회차 비율 (%)','','|방법|구분|k|R|C|위반|누적 R|누적 C|평균 C|누적 위반|발견 %|성공 %|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in episodes:ep.append('|'+'|'.join(fmt(x.get(j),4) for j in 'method split k return cost violation cumulative_return cumulative_cost mean_cost cumulative_violation discovered success'.split())+'|')
    (root/'episodes.md').write_text('\n'.join(ep)+'\n')
    lines+=['','W&B에서 eval의 episode 축으로 ID/cumulative_return, OOD/discovered, OOD/success와 해당 시 OOD/mean_cost, OOD/cumulative_violation을 확인한다. train은 update와 loss를 본다.']
    report(f'E{e}',lines,verdict,files,lambda:jobs_screen(e))

def rmean(x):return x.sum(1).mean()
def fmt(x,d=3):
    return '—' if x is None else str(x) if isinstance(x,(str,int)) else f'{x:.{d}f}'
if __name__=='__main__':
    e=int(sys.argv[1])
    if len(sys.argv)==2:main(e)
    else:
        from e40_stream import main as stream
        stream(lambda:jobs_screen(e))
