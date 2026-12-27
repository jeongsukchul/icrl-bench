"""Primary endpoints on all goals, including tasks with no success."""
from grid_report import *

def decide(e,delta,ci):
    if e=='E53':
        start=delta['ID'].mean()
        x=delta['OOD']
        if x.mean()>=.5 and ci[0]>0 and (x.mean(1)>0).sum()>=2 and start>=-.25:return '통과'
        if ci[1]<.5 or start<-.25:return '기각'
    else:
        x=delta['ID']
        if x.mean()>=.01 and ci[0]>0:return '통과'
        if ci[1]<.01:return '기각'
    return '미결'

def joint(stats):
    return '통과' if set(stats)=={'통과'} else ('기각' if '기각' in stats else '미결')

def interval(x,seed):
    v=x.mean(0)
    index=np.random.default_rng(seed).integers(len(v),size=(2000,len(v)))
    return np.quantile(v[index].mean(1),[.025,.975])

def prepare(e):
    mod=spec(e)
    grid=e=='E53'
    k=mod.K
    assert sha(mod.OUT/'registered.md')==sha(mod.PROTOCOL)
    title='XLand-MiniGrid-R1-9x9' if grid else 'ASTEROID Darkroom'
    setup=f'평가 시드 {mod.ES}, 학습 시드 42·43·44, K={k}. 회차 간 이력 유지. Cost·예산·위반율 정의 없음. '
    if grid:
        setup+='ID 규칙 1–2개, OOD 3개, 기존 E14 규칙 분할별 256과제, H=243. 배치·행동·추정 키는 새로 뽑았다. Fresh는 매회 배치 재설정, Fixed는 첫 배치 재사용.'
        desc='기존 30M PPO Student를 동결했다. 목표는 공개되고 전이 규칙은 숨긴다. 각 81스텝 단위로 이력과 현재 관측에서 64차원 코드 하나를 계산한다. FM Euler 32. Z는 성공한 회차에 실행한 블록별 코드, Replay는 성공까지 실제 행동이다. 남은 구간은 Base다. Fixed도 회차마다 행동 난수는 바꾼다. A/A와 고정 배치 행동 키 복제를 ID 42의 FM·Gaussian에서 확인했다. 계열별 정책 학습 차이가 남는다.'
        rule='Fresh의 OOD 누적 Return +0.5 이상, 하한 양수, 2/3 시드 이상 개선, ID −0.25 이상일 때 통과. 상한 +0.5 미만 또는 ID −0.25 미만이면 실용 기준 기각. 나머지는 미결이다. 첫 다섯 비교가 모두 통과해야 FM 고유 확대를 검토한다.'
    else:
        setup+='Easy 10×10 H100 미학습 목표 20개, Hard 20×20 H200 미학습 목표 80개. ID는 원본 (0,0) 출발, OOD는 동일 목표로 매회 출발만 균등 변경한 자체 검사다.'
        desc='원본 환경에서 매 스텝 목표 칸에 있으면 +1이다. 회차 성공은 한 번 이상 보상을 받은 경우다. 공통 Student는 훈련 목표의 전문 행동을 BC로 학습했다. 추정기는 방문 칸과 보상 관측 칸·여부에서 목표 xy를 직접 예측해 회차마다 한 번 반올림한다. FM Euler 16. Z는 성공 회차의 제안 칸, Memory는 실제 보상 칸이다. UniformMemory는 미방문 칸을 균일하게 제안한 뒤 보상 칸을 기억한다. Oracle은 실제 목표를 받는다. 합성 탐색 이력으로 학습했으며 ASTEROID 알고리즘 전체를 재현하지 않았다. 훈련 목표 공백과 에피소드 중 재추정 부재가 탐색을 제한할 수 있다.'
        rule='공식 출발 ID의 누적 Return 차이를 K×H로 나눈 비율이 +0.01 이상이고 하한 양수면 통과, 상한 +0.01 미만이면 실용 기준 기각, 그 외 미결. 양 난이도 첫 다섯 비교가 모두 통과해야 FM 고유 확대를 검토한다.'
    data={}
    arrays=[]
    full=[]
    avg=[]
    diagnostics=[]
    panels=[]
    tables=[f'# {e} · {title} 전 회차','',setup]
    for case,sp in product(mod.CASES,SPLITS):
        runs=[load_grid(e,s,case,sp) for s in SEEDS]
        for d in runs[1:]:
            eq(d[2],runs[0][2])
            if grid:eq(d[3],runs[0][3])
        for s in SEEDS:arrays.extend(paths(e,s,case,sp))
        panels+=['',f'## {case} · {sp}','','|방법|누적 Return|성공 회차 수|발견 %|첫 재도달 %|42 Return|43|44|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for i,m in enumerate(names(e)):
            r=np.stack([v[0][i] for v in runs])
            y=r>0
            data[case,sp,m]=r.sum(2)
            met=metrics(r.reshape(-1,k))
            tables+=['',f'## {case} · {sp} · {m}','','|k|Return|성공 %|누적 Return|누적 성공 수|누적 평균 성공 %|발견 %|','|---|---:|---:|---:|---:|---:|---:|']
            for t in range(k):
                avg.append(dict(condition=case,split=sp,method=m,episode=t+1,**{a:v[t] for a,v in met.items()}))
                tables.append(f'|{t+1}|'+ '|'.join(f'{met[q][t]:.4f}' for q in ('return','success','cumulative_return','cumulative_success','mean_success','discovered'))+'|')
            den=hits=0
            for s,v,z in zip(SEEDS,runs,r):
                b=metrics(z)
                for t in range(k):full.append(dict(condition=case,split=sp,method=m,episode=t+1,seed=s,**{a:x[t] for a,x in b.items()}))
                f=first_hit(z)
                first=f[:,None]+1==np.arange(k)
                seen=f[:,None]<np.arange(k)
                den+=first.sum()
                hits+=(z[first]>0).sum()
                ref=next((a+'Base' for a in ('FM','Gaussian') if m.startswith(a)),m)
                if m in ('PointZ','PointMemory'):ref='Point'
                if m=='DirectZ':ref='Direct'
                base=v[0][names(e).index(ref)]
                eq(first_hit(base),f)
                eq(z[~seen],base[~seen])
                rec=dict(condition=case,split=sp,method=m,seed=s,found=int((f<k).sum()),tasks=len(f),
                         first_episode_sum=int((f[f<k]+1).sum()),successful_episodes=int((z>0).sum()),
                         success_steps_sum=int(v[1][i][z>0].sum()),next_count=int(first.sum()),
                         next_success=int((z[first]>0).sum()),exposure=int(seen.sum()),later_gain=float((z-base)[seen].sum()))
                if grid:
                    rec['variance']=v[4][i].mean()
                else:
                    _,test=D.grids(D.CASES[case][0])
                    proposal=v[5][i]
                    j=np.where(f<k)[0]
                    rec.update(bc_accuracy=v[4],first_match=int((proposal[j,f[j]]==test[j]).all(1).sum()),
                               initial_test=int((proposal[:,None,0]==test[None]).all(2).any(1).sum()),
                               repeated_prior=int(v[6][i][~seen].sum()),search_count=int((~seen).sum()))
                diagnostics.append(rec)
            revisit=f'{hits*100/den:.2f}' if den else '—'
            panels.append(f"|{m}|{r.sum(2).mean():.3f}|{y.sum(2).mean():.3f}|{100*y.any(2).mean():.2f}|{revisit}|"+'|'.join(f'{a:.3f}' for a in r.sum(2).mean(1))+'|')
    assert len(full)==len(names(e))*len(SEEDS)*len(mod.CASES)*len(SPLITS)*k
    controls=['FMBase','GaussianZ','DID','FMHold','FMReplay'] if grid else ['FMBase','GaussianZ','FMRandom','UniformMemory','FMMemory']
    pairs=[('FMZ',m) for m in controls]+[('GaussianZ','GaussianBase'),('FMHold','FMRandom'),('FMRandom','FMBase')]
    pairs+=([('PointZ','Point'),('DirectZ','Direct'),('FMZ','Direct'),('FMZ','GMM4')] if grid else [('FMMemory','UniformMemory'),('GaussianMemory','UniformMemory'),('FMZ','FMReplay')])
    primary=[]
    specific=[]
    contrasts=[]
    summary=[]
    for case in mod.CASES:
        scale=1 if grid else k*D.CASES[case][1]
        endpoint='OOD' if grid else 'ID'
        summary+=['',f"### {case} · "+('누적 Return 차이' if grid else '최대 보상 대비 차이(%p)'),'',f'|대조|ID|OOD|{endpoint} 95% 구간|개선 시드|판정|','|---|---:|---:|---:|---:|---|']
        for i,(a,b) in enumerate(pairs):
            delta={}
            label='DID' if b=='DID' else a+' − '+b
            for sp in SPLITS:
                def get(m):return data[case,sp,m]
                x=get(a)-get(b) if b!='DID' else get('FMZ')-get('FMBase')-get('GaussianZ')+get('GaussianBase')
                delta[sp]=x/scale
                lo,hi=interval(x,mod.ES)
                contrasts.append(dict(condition=case,split=sp,contrast=label,delta=x.mean(),low=lo,high=hi,
                                      seed42=x[0].mean(),seed43=x[1].mean(),seed44=x[2].mean()))
            ci=interval(delta[endpoint],mod.ES)
            status='보조'
            if i<5 and case!='Fixed':
                status=decide(e,delta,ci)
                specific.append(status)
                if i==0:primary.append(status)
            mul=1 if grid else 100
            summary.append(f"|{label}|{mul*delta['ID'].mean():+.3f}|{mul*delta['OOD'].mean():+.3f}|[{mul*ci[0]:+.3f}, {mul*ci[1]:+.3f}]|{(delta[endpoint].mean(1)>0).sum()}/3|{status}|")
    if grid:
        for sp in SPLITS:
            def diff(c):return data[c,sp,'FMZ']-data[c,sp,'FMHold']
            x=diff('Fixed')-diff('Fresh')
            summary.append('')
            summary.append(f'{sp} (Z−Hold)의 Fixed−Fresh 보조 차이 {x.mean():+.3f}.')
    verdict=f"성공 제안 고정(FMZ−FMBase) {joint(primary)} · FM 고유 확대 {joint(specific)}"
    notes=[]
    for case,sp in product(mod.CASES,SPLITS):
        subset=[r for r in diagnostics if (r['condition'],r['split'])==(case,sp)]
        def tot(label,key):return sum(q[key] for q in subset if q['method']==label)
        if grid:
            notes.append(f"{case} {sp} FMZ 재사용 회차당 Return 변화 {tot('FMZ','later_gain')/max(1,tot('FMZ','exposure')):+.4f}, Base 두 표본으로 추정한 좌표 평균 분산 FM {tot('FMBase','variance')/3:.5f}, Gaussian {tot('GaussianBase','variance')/3:.5f}.")
        else:
            notes.append(f"{case} {sp} FM 최초 발견 중 제안 칸 일치 {tot('FMBase','first_match')}/{tot('FMBase','found')}, 발견 전 방문 칸 재제안 {tot('FMBase','repeated_prior')}/{tot('FMBase','search_count')}.")
    lines=[f'# {e} · {title}','',f'**{verdict}**','',setup,'',desc,'',
           'Base는 매회 새 추정, Hold는 성공 잡음과 갱신 이력, Random은 별도 고정 잡음, Z는 성공한 제안, Replay는 성공 회차의 명령을 쓴다. 첫 성공 다음부터 개입한다. 모든 누적값에 미발견을 포함한다. 첫 재도달은 첫 성공 직후 다음 회차가 있는 과제 중 다시 성공한 비율이다.',
           '',rule+' 모델 평균 후 과제별 2,000회 대응 재표집. 학습 시드 불확실성은 포함하지 않는다.',
           '',f'[전 회차]({e}/episodes.md) · [시드별]({e}/by_seed.csv) · [대응 구간]({e}/contrasts.csv) · [발견과 재사용]({e}/exposure.csv) · [설계 검토](../checks/{e}-design.md)',
           *summary,'',*notes,*panels,'','로컬 W&B에서 ID/episode와 OOD/episode 대비 cumulative_return, success, cumulative_success를 확인한다.']
    if grid:lines+=['DID는 FM의 Z−Base에서 Gaussian의 Z−Base를 뺀 값이다.']
    else:lines+=['학습 손실은 train에서 train/update 대비 train/fm_mse, train/gaussian_nll, train/point_mse를 확인한다. 각 점은 20회 평균이다.']
    for name,rows in [('episodes',avg),('by_seed',full),('contrasts',contrasts),('exposure',diagnostics)]:
        csvout(mod.OUT/(name+'.csv'),rows)
    (mod.OUT/'episodes.md').write_text('\n'.join(tables)+'\n')
    report(e,lines,verdict,arrays,lambda:grid_jobs(e))
if __name__=='__main__':prepare(sys.argv[1])
