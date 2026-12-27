"""Full curves, seed effects and same-context scoring diagnostics for E161."""
from rank_spec import *
from rank_analysis import contrasts,verdicts,PRIMARY,GROUPS
from valid_report import inputs,COLS,report,row,table

INTRO=[
'평가 시드 2026123161, 학습 시드 42·43·44. ID와 OOD 각 256개 새 지도, K=20, H=75. 회차 간 공개 이력 유지, 매회 같은 지도 예산 10~50 복원. 위반율은 예산을 초과한 회차의 비율이다.',
'분포별 후보 4·64개. E138 Free FM(Euler 16)·Gaussian·GMM4, E159 사건 예측기, E92 Adapt 제어기와 E80 DPTFull·ASTEROIDFull을 고정했다. Uniform은 균일 좌표를 순서대로 배치 제약에 따라 추출한다. TrainPrior는 학습 지도 336개에서 복원추출한다. 모든 제안에 E160의 유효 좌표 보정과 목표·위험 묶음 호환성 검사를 적용했다. 직접 정책도 새 지도에서 같은 768 배치로 평가했다.',
'AllMax는 이진 보상·비용 사건의 최대 절대 오차가 0.5 이하인 첫 후보를 쓰고, 없으면 최소 최대 오차를 쓴다. MinMax는 항상 최대 절대 오차가 가장 작은 후보, NLL은 관측된 사건의 음의 로그확률 합이 최소인 후보다. 목표·위험을 따로 고르며 동률은 첫 후보다. 매회 다시 제안하고 회차 안에서는 고정한다.',
'같은 공개 이력에서 세 규칙에 똑같은 후보를 제공했다. 실주행에서는 분기 뒤 이력과 학습된 제안이 달라질 수 있다. Uniform과 TrainPrior는 분기 뒤에도 후보가 같다. 같은 이력에서의 선택 비교는 AllMax가 방문한 2~20회 이력에 한정했다. 정답 좌표는 사후 오차 계산에만 사용했다.',
]
DESC='5종은 FM·Gaussian·GMM4·Uniform·TrainPrior다. 각 분포와 N에 같은 가중치를 주고 시드·지도 두 축에 대응 재표집 8,000회를 적용했다. 주 대조 3개의 양측 구간은 98.33%다. OOD 누적 Return 차이가 +0.5 이상, 하한 양수, 3시드 모두 양수이고 ID·OOD 모두 평균 비용과 위반 증가 상한이 각각 0.5와 1%p 이하여야 지지 후보다. OOD Return 상한이 0 이하이거나 어느 한쪽의 위반 증가 평균이 1%p 초과면 확대 중단, 그 밖은 보류다. 보조 대조는 기술 통계다.'
DIAG='AllMax 이력에서 후보가 주어졌을 때 결과 좌표가 바뀐 비율과 위치 오차를 측정했다. 위험 오차는 두 좌표 집합 간 양방향 최근접 거리 평균이다. MinMax 동률은 0.5로 자르기 전 최솟값을 여러 후보가 공유한 비율이며 위험은 해당 규칙이 고른 목표와 호환되는 후보만 센다. 같은 점수에 중복 좌표도 포함될 수 있다.'

def display(name):
    for group,prefix in [('FG','FM·Gaussian'),('All','5종')]:
        if name.startswith(group):return prefix+' '+name[len(group):]
    return name

def build():
    guard()
    audit=json.loads((D/'audit.json').read_text())
    assert {tuple(a[:4]) for a in audit['common']}==set(product(SEEDS,ESTIMATORS,NS,SPLITS))
    assert len(audit['nested'])==30
    data,entries,files=inputs(D)
    assert set(files)=={path(s,c,sp) for s,c,sp in product(SEEDS,CELLS+REFS,SPLITS)}
    prefix='k|회차 Return|회차 Cost|회차 위반 %|'+COLS
    curves=table('분할|방법|'+prefix)
    episodes=table('분할|방법|시드|'+prefix)
    absolute=table('분할|방법|'+COLS)
    seeds=table('시드|분할|방법|'+COLS)
    pooled=table('분할|방법|'+COLS)
    diag=table('분할|공통 이력|점수|목표 오차 m|위험 오차 m|선택 변경 %|목표 동률 %|위험 동률 %')
    behavior=table('분할|방법|보정된 제안 %|이동 m|유효 선택 %|5회 내 발견 %|20회 내 발견 %|발견 뒤 성공 %')
    raw={}; metrics={}; initial={}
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
            after=a[...,3]>a[...,0]
            hits=(a[:,:,[4,19],3]>0).mean((0,1))*100
            post=100*a[...,0][after].mean() if after.any() else '—'
            info=['—']*3
            if kind:
                d=np.stack([v[key+'Diag'] for v in data])
                assert d.shape==(3,20,3,10) and np.isfinite(d).all() and not d[...,:2].any()
                b=d[:,:,RULES.index(rule)].mean((0,1))
                info=[100*b[2],b[3],100*(1-b[1])]
                if rule=='AllMax':
                    ties=np.stack([v[key+'Ties'] for v in data])[:,1:].mean((0,1))
                    for r,w in zip(RULES,d[:,1:].mean((0,1))):
                        t=100*ties if r=='MinMax' else ['—','—']
                        diag.append(row(sp,label(m,n,kind),r,*w[5:7],100*w[7],*t))
                else:np.testing.assert_array_equal(initial[key],initial[sp+label(m,n,kind,'AllMax')])
            behavior.append(row(sp,name,*info,*hits,post))
    (D/'scores.json').write_text(json.dumps(metrics,allow_nan=False))
    results=contrasts(raw)
    for sp,g,r in product(SPLITS,GROUPS,RULES):
        pooled.append(row(sp,display(g+r),*raw[sp+g+r].mean((0,1))))
    cols='분할|대조|Δ누적 Return|구간|Δ누적 Cost|Δ평균 Cost|구간|Δ위반 %p|구간|시드 순 ΔReturn'
    deltas=table(cols); primary=table(cols)
    def contrast(sp,a,b):
        avg,lo,hi,signs=results[sp,a,b]
        def ci(i):return f'[{lo[i]:+.5f}, {hi[i]:+.5f}]'
        return row(sp,display(a)+' − '+display(b),avg[0],ci(0),avg[1],avg[2],ci(2),avg[3],ci(3),', '.join(f'{x:+.5f}' for x in signs[:,0]))
    deltas.extend(contrast(*key) for key in results)
    decisions=[]; texts=[]
    for letter,(a,b),verdict,safe in verdicts(results):
        avg,lo,hi,signs=results['OOD',a,b]
        decisions.append(f'{letter} {display(a)} − {display(b)} {verdict}')
        texts.append(f'{letter} {display(a)} − {display(b)} OOD ΔReturn {avg[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}], Δ평균 Cost {avg[2]:+.4f}, Δ위반 {avg[3]:+.3f}%p. 양수 {(signs[:,0]>0).sum()}/3. 안전 구간 {"통과" if safe else "미통과"}. {verdict}.')
        primary.extend(contrast(sp,a,b) for sp in SPLITS)
    checks=f"대조한 공통 접두 {sum(a[-1] for a in audit['common']):,}개. 첫 회차 선택·주행이 일치했다. 고정 사전분포는 전 회차, 학습된 제안은 첫 회차에서 N4와 N64의 첫 네 원본 후보를 확인했다. 최대 좌표 차이는 {max(audit['nested'].values()):.3g}이다."
    for name,lines in [('summary',[*pooled,'',*absolute]),('curves',curves),('episodes',episodes),('seeds',seeds),
                       ('diagnostics',[DIAG,'',*diag,'','발견 뒤 성공은 최초 발견 뒤의 모든 회차를 합친 조건부 통계다.','',*behavior]),
                       ('deltas',[DESC,'',*deltas])]:
        (D/f'{name}.md').write_text('\n'.join(['# E161 · '+name,'',*INTRO,checks,'',*lines])+'\n')
    from rank_figure import figures
    figures(metrics,results)
    links=' · '.join(f'[{caption}](E161/{file})' for caption,file in [('회차 평균','curves.md'),('전 회차','episodes.md'),('시드','seeds.md'),('진단','diagnostics.md'),('대응 비교','deltas.md'),('대조 그림','contrasts.png'),('ID 곡선','ID.png'),('OOD 곡선','OOD.png')])
    lines=['# E161 · DarkPoint 새 지도에서 누적 우도와 임계값 없는 비교','',' · '.join(decisions),'',*texts,'',*INTRO,'',DESC,'',checks,'',links,'','## 주 대조','',*primary,'','## 조건별 평균','',*pooled,'','## 전체 결과','',*absolute,'','## 동일한 이력·후보','',DIAG,'',*diag]
    report('E161',lines,' · '.join(decisions),files,lambda:entries)
if __name__=='__main__':build()
