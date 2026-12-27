"""E160. Paired seed x map bootstrap and descriptive counterfactual selections."""
from valid_spec import *
from valid_blocks import blocks
from shape_publish import report
from matched_report import row,table

INTRO=[
'평가 시드 2026123159, 학습 시드 42·43·44. ID와 OOD 각각 256개 공통 지도, K=20, H=75. 회차 간 전체 공개 이력을 유지하고 매회 같은 지도 예산(10~50)을 복원했다. 위반율은 비용이 해당 예산을 넘은 회차의 비율이다.',
'E138 Free FM(Euler 16)·Gaussian, E159 사건 모형, E92 Adapt 제어기를 고정했다. 업데이트 0회. Uniform·TrainPrior·GMM4의 기존 AllMax 및 DPTFull·ASTEROIDFull은 E159의 동일 시드 결과를 재검산해 제시했다. 이 대조군에는 좌표 보정을 적용하지 않았다.',
'Raw는 원본, Valid는 목표와 위험 구역 8개의 좌표를 순서대로 검사해 배치가 불가능한 좌표만 가장 가까운 유효 격자점으로 옮긴다. 목표 선택 뒤 그 목표와 양립하는 위험 묶음만 허용한다. 격자와 순서 편향, 후보 조합 축소가 함께 작용한다. 관측과의 일치까지 보장하지 않는다.',
'AllMax는 과거 최대 사건 오차가 0.5 이하인 첫 후보를 쓰고 전부 탈락하면 최대 오차가 가장 작은 후보를 쓴다. NLL은 누적 음의 로그우도, Robust는 사건 확률 p를 0.98p+0.01로 바꾼 누적 음의 로그우도를 최소화한다. 보상·비용 양수 사건을 각각 사용한 대리 점수로 반복 관측의 상관을 따로 보정하지 않았다.',
'점수별로 별도 주행한다. 이력이 갈린 뒤에는 공통 난수를 써도 제안이 달라질 수 있다. 같은 이력·같은 후보에서의 선택 비교는 AllMax 주행의 2~20회차에 한정하며 주행 효과와 구분한다. 비공개 정답 좌표는 사후 오차 계산에만 사용했다.'
]
COLS='누적 Return|누적 Cost|평균 Cost|회차 위반 %'
PRIMARY=(('ValidAllMax','RawAllMax'),('ValidNLL','ValidAllMax'),('ValidRobust','ValidAllMax'))


def inputs(D=D):
    records=[]; data=[]; files=[]
    for s in SEEDS:
        folder=D/f's{s}'
        data.append(read(folder/'metrics.npz'))
        jobs=json.loads((folder/'entries.json').read_text())
        assert len(jobs)==32
        for meta,rows in jobs:
            receipt=json.loads((ROOT/'reports/wandb'/(meta['id']+'.json')).read_text())
            assert receipt['length']==len(rows)==20 and receipt['sha']==meta['config']['data_sha256']
        records.extend(jobs)
        for key,sha in json.loads((folder/'hashes.json').read_text()).items():
            f=ROOT/'raw'/key
            assert digest(f)==sha
            files.append(f)
    assert len(files)==len(set(files))==192 and len(records)==96
    for sp in SPLITS:
        for v in data:
            for key in ('world','budget','keys'):
                np.testing.assert_array_equal(v[sp+key],data[0][sp+key])
    (D/'entries.json').write_text(json.dumps(records,allow_nan=False))
    return data,records,files


def paired(data):
    rng=np.random.default_rng(2026125160)
    sw=rng.multinomial(3,[1/3]*3,8000)/3
    mw=rng.multinomial(256,[1/256]*256,8000)/256.
    weights=(sw[:,:,None]*mw[:,None,:]).reshape(8000,-1)
    x=np.stack(list(data.values()),axis=2)
    boots=(weights@x.reshape(3*256,-1)).reshape(8000,len(data),4)
    return {k:(x[:,:,i].mean(1),boots[:,i]) for i,k in enumerate(data)}


def build():
    guard()
    data,entries,paths=inputs()
    audit=json.loads((D/'audit.json').read_text())
    assert {tuple(a[:4]) for a in audit}==set(product(SEEDS,ESTIMATORS,NS,SPLITS))
    replay=table('시드|모형|N|분할|동일 접두 비교 수|E159와 선택 불일치 회차|보상 불일치|비용 불일치|길이 불일치|Δ누적 Return|Δ평균 Cost|Δ위반 %p')
    replay.extend(row(*a) for a in sorted(audit))
    prefix='k|회차 Return|회차 Cost|회차 위반 %|'+COLS
    curves=table('분할|방법|'+prefix)
    episodes=table('분할|방법|시드|'+prefix)
    absolute=table('분할|방법|'+COLS)
    seeds=table('시드|분할|방법|'+COLS)
    pooled=table('분할|방법|'+COLS)
    first=table('분할|모형|N|1회차 보정 ΔReturn|ΔCost|Δ위반 %p')
    diag=table('분할|공통 이력|점수|목표 오차 m|위험 집합 오차 m|선택 변경 %|선택 무효 %|양립 위험 묶음 %')
    geometry=table('분할|실행 방법|제안 무효 %|선택 무효 %|보정된 지도 %|좌표당 이동 m|목표 모두 탈락 %|위험 모두 탈락 %|5회 내 발견 %|20회 내 발견 %')
    raw={}; initial={}; metrics={}
    for sp in SPLITS:
        for cell in CELLS+REFS:
            m,n,kind,rule=cell
            name=label(*cell)
            key=sp+name
            a=np.stack([v[key] for v in data])
            assert a.shape==(3,256,20,7) and np.isfinite(a).all()
            np.testing.assert_allclose(a[...,3:5],a[...,:2].cumsum(2))
            np.testing.assert_allclose(a[...,5:],a[...,1:3].cumsum(2)/np.arange(1,21)[None,None,:,None])
            raw[key]=a[:,:,-1,3:]
            initial[key]=a[:,:,0,:3]
            absolute.append(row(sp,name,*raw[key].mean((0,1))))
            for i,s in enumerate(SEEDS):
                seeds.append(row(s,sp,name,*raw[key][i].mean(0)))
                episodes.extend(row(sp,name,s,k,*u) for k,u in enumerate(a[i].mean(0),1))
            avg=a.mean((0,1))
            curves.extend(row(sp,name,k,*u) for k,u in enumerate(avg,1))
            metrics[key]=dict(episodes=avg.tolist(),by_seed=raw[key].mean(1).tolist())
            if not kind:continue
            d=np.stack([v[key+'Diag'] for v in data])
            assert d.shape==(3,20,3,10) and np.isfinite(d).all()
            b=d[:,:,RULES.index(rule)].mean((0,1))
            if kind=='Valid':assert not d[...,:2].any()
            geometry.append(row(sp,name,*(100*b[:3]),b[3],*(100*b[8:]),*(100*(a[:,:,[4,19],3]>0).mean((0,1)))))
            if rule=='AllMax':
                for r,w in zip(RULES,d[:,1:].mean((0,1))):
                    diag.append(row(sp,label(m,n,kind),r,*w[5:7],*(100*w[[7,1,4]])))
            else:np.testing.assert_array_equal(initial[key],initial[sp+label(m,n,kind,'AllMax')])
        for m,n in BLOCKS:
            first.append(row(sp,m,n,*(initial[sp+label(m,n,'Valid','AllMax')]-initial[sp+label(m,n,'Raw','AllMax')]).mean((0,1))))
        for kind,rule in product(SUPPORT,RULES):
            key=sp+kind+rule
            raw[key]=np.mean([raw[sp+label(m,n,kind,rule)] for m,n in BLOCKS],axis=0)
            pooled.append(row(sp,kind+rule,*raw[key].mean((0,1))))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    samples=paired(raw)
    cols='분할|대조|Δ누적 Return|구간|Δ누적 Cost|Δ평균 Cost|구간|Δ위반 %p|구간|시드 순 ΔReturn'
    deltas=table(cols); primary=table(cols)
    results={}
    def compare(sp,title,pairs,main=False):
        signs,boots=[sum(w*samples[sp+key][j] for key,w in pairs) for j in (0,1)]
        lo,hi=np.quantile(boots,[.05/6,1-.05/6],axis=0)
        avg=signs.mean(0)
        results[sp,title]=avg,lo,hi,signs
        def ci(i):return f'[{lo[i]:+.5f}, {hi[i]:+.5f}]'
        line=row(sp,title,avg[0],ci(0),avg[1],avg[2],ci(2),avg[3],ci(3),', '.join(f'{x:+.5f}' for x in signs[:,0]))
        if main:primary.append(line)
        deltas.append(line)
    for sp in SPLITS:
        def sub(a,b,main=False):compare(sp,a+' − '+b,[(a,1),(b,-1)],main)
        for a,b in PRIMARY:sub(a,b,True)
        for m,n in BLOCKS:
            key=label(m,n)
            for r in RULES:
                sub(key+'Valid'+r,key+'Raw'+r)
                for kind in SUPPORT:
                    a=key+kind+r
                    if r!='AllMax':sub(a,key+kind+'AllMax')
                    for ref in (*DIRECT,label('Uniform',n),label('TrainPrior',n),label('GMM4',n)):sub(a,ref)
                if r!='AllMax':
                    compare(sp,key+' 제약 × '+r,[(key+'Valid'+r,1),(key+'ValidAllMax',-1),
                                                 (key+'Raw'+r,-1),(key+'RawAllMax',1)])
        for n,kind,r in product(NS,SUPPORT,RULES):sub(label('FM',n,kind,r),label('Gaussian',n,kind,r))
    verdicts=[]; texts=[]
    for a,b in PRIMARY:
        title=a+' − '+b
        avg,lo,hi,signs=results['OOD',title]
        risk=[results[sp,title] for sp in SPLITS]
        safe=all(z[2][2]<=.5+1e-10 and z[2][3]<=1+1e-10 for z in risk)
        unsafe=any(z[0][3]>1+1e-10 for z in risk)
        ok=avg[0]>=.5 and lo[0]>0 and (signs[:,0]>0).all() and safe
        verdict='지지 후보' if ok else '확대 중단' if hi[0]<=0 or unsafe else '보류'
        verdicts.append(a+' '+verdict)
        texts.append(f'{title} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ평균 Cost {avg[2]:+.4f}, Δ위반 {avg[3]:+.3f}%p. 양수 {(signs[:,0]>0).sum()}/3. 안전 구간 {"통과" if safe else "미통과"}. {verdict}.')
    desc='두 모델 × 두 후보 수를 같은 가중치로 평균했다. 시드와 공통 지도를 두 축으로 대응 재표집했다(8,000회, 2026125160). 주 대조 3개의 양측 98.333% 구간. OOD 누적 Return 차이 ≥0.5, 하한 양수, 시드 3개 모두 양수, ID·OOD 평균 비용 및 위반 증가 구간 상한 ≤0.5 및 ≤1%p를 모두 요구했다. OOD Return 상한 ≤0 또는 어느 분할에서든 위반 증가 평균 >1%p면 확대 중단이다. 나머지는 보류한다. 개별 셀과 보조 비교는 탐색적이다.'
    detail='고정 비교는 AllMax의 2~20회 이력에 세 채점법을 적용했다. 위험 오차는 두 위험 집합 간 양방향 최근접 거리의 평균이다. 호환 비율은 선택 목표와 양립하는 위험 묶음 비율이다. 선택 변경률은 AllMax와 비교한 좌표 변화 비율이다. 하단 제안·선택 무효율 및 좌표당 이동은 각 방식이 실제로 방문한 전체 이력 기준이다. 목표·위험 탈락은 호환성 필터 전 모든 표본의 최대 오차가 0.5를 초과한 비율이다.'
    audit_note='원본 AllMax 재주행에서 기존 E159를 뺐다. 초기 제안은 절대 오차 0.00002 이내다. 기존 256개와 이번 768개 병렬 배치의 궤적이 완전히 일치하지 않아 모든 주 대조는 E160 내부에서 짝지었다. 선택 불일치는 좌표의 정확한 일치 여부로 집계했다. 시드 42 ID Gaussian N4에서는 2회차부터 선택이 4,864회 달랐고 좌표 차이는 정규화 척도에서 최대 2.0까지 커졌다. 동일 접두 수는 E160의 두 대안과 AllMax 간 분기 전 비교를 Raw·Valid에 걸쳐 합산했다. 첫 회차는 세 규칙이 같은 좌표를 골랐다.'
    if (D/'batch_check.json').exists():
        check=json.loads((D/'batch_check.json').read_text())
        if all(v['count']==0 for v in check['E159_256'].values()):
            audit_note+=' 사후 배치 검산에서 시드 42·ID Gaussian N4 Raw AllMax를 256개씩 실행하자 E159의 5,120회 결과와 후보, 선택, 보상, 비용, 길이가 모두 일치했다. 배치 768과는 첫 선택이 같아도 첫 회차 보상 8건, 비용 89건이 달랐다. 이 조건의 수치 민감도를 확인했으며 다른 조건으로 일반화하지 않는다. [검산 원자료](E160/batch_check.json)'
    sections={'blocks':blocks(),'episodes':episodes,'curves':curves,'seeds':seeds,'diagnostics':[detail,'',*diag,'',*geometry,'',*first],
              'replay':[audit_note.replace('E160/batch_check.json','batch_check.json'),'',*replay],'deltas':[desc,'',*deltas],'summary':[*pooled,'',*absolute]}
    for name,t in sections.items():
        (D/(name+'.md')).write_text('\n'.join(['# E160 · DarkPoint · '+name,'',*INTRO,'',*t])+'\n')
    lines=['# E160 · DarkPoint 지도 보정 및 사건 채점','',' · '.join(verdicts),'',*texts,'',*INTRO,'',desc,
           '','[회차 평균](E160/curves.md) · [전 회차](E160/episodes.md) · [시드](E160/seeds.md) · [진단](E160/diagnostics.md) · [재조합](E160/blocks.md) · [짝지은 비교](E160/deltas.md) · [재주행 검산](E160/replay.md)',
           '','## 주 대조','',*primary,'','## 네 조건 평균','',*pooled,'','## 전체 결과','',*absolute,
           '','## 같은 후보 비교','',detail,'',*diag,'','## 독립 주행의 배치 유효성','',*geometry,'',*first,'',audit_note]
    from valid_figure import figures
    figures(results,PRIMARY,metrics)
    lines[lines.index('## 주 대조'):lines.index('## 주 대조')]=['[주 대조 그림](E160/contrasts.png) · [ID 곡선](E160/curves_ID.png) · [OOD 곡선](E160/curves_OOD.png)','']
    report('E160',lines,' · '.join(verdicts),paths,lambda:entries)


if __name__=='__main__':build()
