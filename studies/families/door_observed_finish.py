"""E256 paired verification, local-only tracking and publication."""
from door_observed import *
from shape_publish import package,report
import traceback
def checked(s,name,i):
    x=json.loads(path(s,name,i).read_text())
    assert (x['method'],x['seed'],x['eval_seed'])==(name,s,ES+i)
    assert (x['split'],x['obj'],x['trial'])==CASES[i]
    assert 0<=x['contacts']<=x['attempts']<=20 and len(x['trace'])==x['attempts']
    assert np.isfinite(x['opening']) and x['success']==(x['opening']>.9)
    assert x['success'] or x['attempts']==20
    assert x['trace'][0][0]==0
    for j,(n,k,b) in enumerate(x['trace']):
        assert 0<=n<=j and len(k)==64
        if name.startswith('FM'):
            assert b in range(4)
            if n==0 or name=='FM':assert b==0
    return x
def paired(d):
    g=np.array([k.split('_')[0] for sp,k,t in CASES if sp=='OOD'])
    units=np.unique(g)
    assert len(units)==6 and d.shape==(3,170)
    sums=np.array([d[:,g==u].sum() for u in units])
    den=np.array([3*(g==u).sum() for u in units])
    ix=np.random.default_rng(ES).integers(0,6,(10000,6))
    lo,hi=np.quantile(sums[ix].sum(1)/den[ix].sum(1),[.025,.975])
    passed=d.mean()>=.05 and lo>0 and d.mean(1).min()>0
    result=f'{d.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}], 시드별 '+', '.join(f'{x*100:+.2f}' for x in d.mean(1))+'%p'
    return passed,hi<.05,result
def decide(rep,main):
    if rep[1]:return '첫 표본 대비 5%p 개선 주장 중단'
    if rep[0] and main[1]:return '점군 대용치의 5%p 추가 이득 주장 중단'
    if rep[0] and main[0]:return '점군 대용치 채점 기여 후보'
    return '보류'
def finish():
    assert not halted() and json.loads((D/'manifest.json').read_text())==meta()
    assert len(list(RAW.glob('*.json')))==3450
    rows=[];arrays={};entries=[];first={}
    for s,m in JOBS:
        rr=[checked(s,m,i) for i in range(len(CASES))]
        if m.startswith('FM'):
            hashes=[r['trace'][0][1] for r in rr]
            assert first.setdefault(s,hashes)==hashes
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
        conf,_=package('E256','Door observed','ASTEROID',m,s,metrics,environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,history='all contacted transitions, within trial',ID_assets=12,OOD_assets=34,trials=5)
        conf['config'].update(comparison_suite='door256',comparison_variable='observed_cloud_score',training_budget='E235 frozen, zero new updates')
        conf['job_type']='eval'
        entries.append((conf,metrics))
    def stat(m,sp='OOD',k=0):
        return np.stack([arrays[s,m,sp][k] for s in SEEDS])
    rep,main=[paired((stat('FMVerify')-stat(m))[:,:,-1]) for m in ('FM','FMZero')]
    verdict=decide(rep,main)
    notes=['[설계와 전체 수기 규칙](E256/registered.md)', '[혼합 · 휴리스틱 포함] 전군. [휴리스틱] 추론 시 1200점 좌표 통계, 푸리에 특징, 과거 행동과 변위 통계. [정답 참조] 실행기에서 대상 링크 분할. [휴리스틱] 추론에서 직전 점군 각 점과 접촉 후 첫 관측 점군의 최근접점 차이를 요약해 생성기와 채점에 공통 공급한다. 관절 기반 흐름은 정책에 전달하지 않는다.',
      '[휴리스틱] 실행 시 표면 최근접점 보정, 대상 점이 없을 때 전체 표면 사용. [휴리스틱] 매번 그리퍼를 초기화하고 0.2m에서 접근해 흡착, 정규화 방향으로 속도 0.4로 100틱 당긴다.',
      '[휴리스틱] FM은 4개 중 첫 표본. [휴리스틱] FMVerify는 과거 접촉의 점군 변위 대용치와 예측 간 평균제곱오차 최소, FMZero는 채점에만 관측 대신 0을 넣어 예측 변위 제곱 평균 최소. [휴리스틱] 동률은 첫 최솟값. 빈 이력에서는 동일 첫 행동을 검산했다. 생성기에는 점군 피드백 유지. 분기 뒤 서로 다른 경로가 가능하다.',
      '[휴리스틱 · 학습 전용] E235 최대 변위점 전문가 시연, 첫 순회 최대 7개 라벨. [정답 참조] 관절 변환 지도. DPT는 전문가 이력, ASTEROID는 Student 재수집 두 차례, FM은 ASTEROID 자료로 학습했다. 이번에는 전부 동결했다.',
      '학습 시드 42·43·44, 평가 2026125240–2026125469. ID 12개×5, OOD 34개×5. K1 H20. 접촉 이력은 시행 안에서 유지하고 시행 간 초기화한다. 90% 초과 개방 성공, 접촉 실패도 시도 수에 포함한다. Return·Cost·예산·위반율은 미정의.',
      '원본 6개 물체 단위 10000회 짝 재표집 95% 구간. 같은 물체·체크포인트를 재사용했고 훈련 시드 불확실성은 구간에 미반영. 물체 외삽이나 FM 고유 효과는 미확인.']
    lines=['# E256 · Ambiguous Door 점군 변위 채점','',f'**{verdict}**','',f'OOD 주대조 FMVerify − FMZero {main[2]}',f'OOD 선행 FMVerify − FM {rep[2]}','[전체 시도 및 시드별 대조](E256/episodes.md) · [시행별 데이터](../raw/E256-trials.json)','',*notes]
    details=['# E256 · 시도별 누적 성공률','',*notes]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|방법|성공률|평균 시도|최종 개방 비율|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        details+=['',f'## {sp}','','|방법|시드|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in NAMES:
            h=stat(m,sp)
            dpt,ast=[(h-stat(b,sp))[:,:,-1].mean(1)*100 for b in NAMES[:2]]
            lines.append(f'|{m} [혼합 · 휴리스틱 포함]|{h[:,:,-1].mean():.2%}|{stat(m,sp,1).mean():.2f}|{stat(m,sp,2).mean():.3f}|{dpt.mean():+.2f}|{ast.mean():+.2f}|')
            for j,s in enumerate(SEEDS):
                details.append(f'|{m} [혼합 · 휴리스틱 포함]|{s}|{dpt[j]:+.2f}|{ast[j]:+.2f}|'+'|'.join(f'{v:.2%}' for v in h[j].mean(0))+'|')
    lines+=['','W&B에서 attempt를 가로축으로 ID/success_by_attempt, OOD/success_by_attempt를 비교한다.']
    raw=ROOT/'raw/E256-trials.json'
    write(raw,rows);write(D/'entries.json',entries)
    (D/'episodes.md').write_text('\n'.join(details)+'\n')
    report('E256',lines,verdict,[raw],lambda:entries)
    log('검산 '+verdict+' · 주대조 '+main[2]+' · 선행 '+rep[2])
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
        finalize('E256','E256')
        log('보고서 발행 완료')
