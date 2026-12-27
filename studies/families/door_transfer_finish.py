"""E241 paired verification, local-only tracking and publication."""
from door_transfer import *
from shape_publish import package,report
import traceback
def checked(s,name,i,original):
    x=original[s,name,ES+i] if name in REFERENCE else json.loads(path(s,name,i).read_text())
    assert (x['method'],x['seed'],x['eval_seed'])==(name,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    assert x['trace'][0][0]==0
    for j,(n,k,b,*extras) in enumerate(x['trace']):
        assert 0<=n<=j and len(k)==64
        if name not in ('DPT','ASTEROID'):
            assert b in range(4)
            if n==0 or name in (*GENERATORS,'FM'):assert b==0
        if name not in REFERENCE:assert len(extras)==2 and all(len(h)==64 for h in extras)
    return x
def confirm(base,variant):
    assert base['trace'][0][1]==variant['trace'][0][1]
    same=True
    for l,r in zip(base['trace'],variant['trace']):
        assert l[3]==r[3]
        if same:assert l[4]==r[4]
        same=same and l[1]==r[1]
def paired(d):
    g=np.array([k.split('_')[0] for sp,k,t in CASES if sp=='OOD'])
    units=np.unique(g)
    assert len(units)==6 and d.shape==(3,170)
    sums=np.array([d[:,g==u].sum() for u in units])
    den=np.array([3*(g==u).sum() for u in units])
    ix=np.random.default_rng(ES+1).integers(0,6,(10000,6))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.00625,.99375])
    passed=d.mean()>=.05 and lo>0 and d.mean(1).min()>0
    result=f'{d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], 시드별 '+', '.join(f'{x*100:+.2f}' for x in d.mean(1))+'%p'
    return passed,hi<.05,result
def decide(a,b):
    if a[0] and b[0]:return '전이 후보'
    if a[1] or b[1]:return '확대 중단'
    return '보류'
def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==4140
    original={(r['seed'],r['method'],r['eval_seed']):r for r in json.loads(SOURCE.read_text())}
    assert len(original)==3450
    rows=[];arrays={};entries=[];first={};baseline={}
    for s,m in itertools.product(SEEDS,ALL):
        rr=[checked(s,m,i,original) for i in range(len(CASES))]
        if m.startswith('FM'):
            hashes=[r['trace'][0][1] for r in rr]
            assert first.setdefault(s,hashes)==hashes
        elif m in GENERATORS:baseline[s,m]=rr
        elif m in NAMES:
            g=next(v for v in GENERATORS if m.startswith(v))
            for a,b in zip(baseline[s,g],rr):confirm(a,b)
        rows.extend(rr)
        metrics=[{'attempt':j} for j in range(1,21)]
        for sp in ['ID','OOD']:
            group=[r for r in rr if r['split']==sp]
            lengths=np.array([r['attempts'] for r in group])
            angles=np.array([r['opening'] for r in group])
            hit=(np.array([r['success'] for r in group])[:,None] & (lengths[:,None]<=np.arange(1,21))).astype(float)
            arrays[s,m,sp]=hit,lengths,angles
            for j,line in enumerate(metrics):line[sp+'/success_by_attempt']=float(hit[:,j].mean())
            metrics[-1].update({sp+'/mean_attempts':float(lengths.mean()),sp+'/final_opening':float(angles.mean())})
        conf,_=package('E241','Door transfer','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door241',comparison_variable='generator_and_score',training_budget='E235 frozen, zero new updates',source='E240' if m in REFERENCE else 'E241')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    assert len(rows)==7590 and len(entries)==33
    def score(g,suffix=''):return stat(g+suffix)[:,:,-1]
    def effect(g,rule):return score(g,'Verify')-score(g,rule)
    verdicts=[];comparisons=[]
    for g in GENERATORS:
        a,b=[paired(effect(g,r)) for r in ('','Zero')]
        result=decide(a,b)
        verdicts.append(result)
        comparisons.extend([f'### {g} · {result}',f'- OOD Verify − 첫 표본 {a[2]}',f'- OOD Verify − Zero {b[2]}',
          f"- 보조 OOD {g}Verify − FMVerify {(score(g,'Verify')-score('FM','Verify')).mean()*100:+.2f}%p",
          f"- 보조 OOD Verify − 첫 표본 개선폭의 {g} − FM 차이 {(effect(g,'')-effect('FM','')).mean()*100:+.2f}%p",
          f"- 보조 OOD Verify − Zero 개선폭의 {g} − FM 차이 {(effect(g,'Zero')-effect('FM','Zero')).mean()*100:+.2f}%p",''])
    passes=verdicts.count('전이 후보')
    verdict='두 생성기 전이 후보' if passes==2 else '제한적 전이 후보' if passes==1 else '두 생성기 확대 중단' if verdicts.count('확대 중단')==2 else '보류'
    notes=['[혼합 · 휴리스틱 포함] 전군. [휴리스틱] 추론 시 1200점 좌표 통계, 푸리에 특징, 과거 행동과 변위 통계. [정답 참조] 대상 링크 분할 및 관절 변위로 계산한 점 흐름.',
      '[휴리스틱] 실행 시 표면 최근접점 보정, 대상 점이 없을 때 전체 표면 사용. [휴리스틱] 매번 그리퍼를 초기화하고 0.2m에서 접근해 흡착, 정규화 방향으로 속도 0.4로 100틱 당긴다.',
      '[휴리스틱] Gaussian·GMM4·FM 기본군은 4개 중 첫 표본. [휴리스틱] Verify는 과거 접촉의 관측 변위와 예측 간 평균제곱오차 최소, [휴리스틱] Zero는 채점에만 관측 대신 0을 넣어 예측 변위 제곱 평균 최소. 빈 이력에서는 동일 첫 행동을 검산했다. 생성기에는 실제 피드백 유지. 분기 뒤 서로 다른 경로가 가능하다.',
      '[휴리스틱 · 학습 전용] E235 최대 변위점 전문가 시연, 첫 순회 최대 7개 라벨. [정답 참조] 관절 변환 지도. DPT는 전문가 이력, ASTEROID는 Student 재수집 두 차례, 세 생성기는 ASTEROID 자료로 학습했다. 이번에는 전부 동결했다.',
      '학습 시드 42·43·44, 평가 2026125240–2026125469. ID 12개×5, OOD 34개×5. K1 H20. 접촉 이력은 시행 안에서 유지하고 시행 간 초기화한다. 90% 초과 개방 성공, 접촉 실패도 시도 수에 포함한다. Return·Cost·예산·위반율은 미정의.',
      '원본 6개 물체 단위 10000회 짝 재표집. 주대조 네 개에 각각 98.75% 구간 적용. 같은 물체·체크포인트를 재사용했고 훈련 시드 불확실성은 구간에 미반영. 물체 외삽이나 FM 고유 효과는 미확인.']
    lines=['# E241 · Ambiguous Door 검증기 전이','',f'**{verdict}**','','DPT·ASTEROID와 FM 3조건은 E240의 동일 시행 3450개를 재사용했다. Gaussian·GMM4는 4140개를 추가했다.','',*comparisons,'[전체 시도 및 시드별 대조](E241/episodes.md) · [시행별 데이터](../raw/E241-trials.json)','',*notes]
    details=['# E241 · 시도별 누적 성공률','',*notes]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|방법|성공률|평균 시도|최종 개방 비율|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        details+=['',f'## {sp}','','|방법|시드|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in ALL:
            h=stat(m,sp)
            dpt,ast=[(h-stat(b,sp))[:,:,-1].mean(1)*100 for b in ('DPT','ASTEROID')]
            lines.append(f'|{m}|{h[:,:,-1].mean():.2%}|{stat(m,sp,1).mean():.2f}|{stat(m,sp,2).mean():.3f}|{dpt.mean():+.2f}|{ast.mean():+.2f}|')
            for j,s in enumerate(SEEDS):
                details.append(f'|{m}|{s}|{dpt[j]:+.2f}|{ast[j]:+.2f}|'+'|'.join(f'{v:.2%}' for v in h[j].mean(0))+'|')
    lines+=['','W&B에서 attempt를 가로축으로 ID/success_by_attempt, OOD/success_by_attempt를 비교한다.']
    raw=ROOT/'raw/E241-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E241',lines,verdict,[raw],lambda:entries)
    log('검산 '+verdict+' · '+str(dict(zip(GENERATORS,verdicts))))
def sync():
    from length_finish import publish,pending
    publish([e for e in json.loads((D/'entries.json').read_text()) if pending(e)])
if __name__=='__main__':
    if sys.argv[1:]==['sync']:sync()
    else:
        finish()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=120)
        except Exception:traceback.print_exc()
        if halted():raise SystemExit(8)
        from finalize import finalize
        finalize('E241','E241')
        log('보고서 발행 완료')
