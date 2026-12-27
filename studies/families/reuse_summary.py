"""Paired preregistered decisions and complete adaptation curves."""
from reuse_report import *

def assess(e,delta,sparse):
    j=1 if e=='E51' else 0
    u=delta['OOD'][:,:,j]
    gain=u.mean()
    floor=delta['ID'][:,:,j].mean()
    lo=ci(e,u.mean(0))[0]
    wins=(u.mean(1)>0).sum()
    if sparse:return '미결(희소)'
    if gain<=0 or floor<(-.25 if j else -1):return '기각'
    dense_ok=not j or all(x[:,:,0].mean()>=0 for x in delta.values())
    return '통과' if dense_ok and gain>=(.5 if j else 1) and lo>0 and wins>=2 else '미결'

def ci(e,x):
    if e=='E52':x=x.reshape(32,48,*x.shape[1:]).mean(1)
    idx=np.random.default_rng(ES[e]+71).integers(len(x),size=(2000,len(x)))
    return np.quantile(x[idx].mean(1),[.025,.975],axis=0)

def verify_design(e):
    total=0
    for case,s in product(CONDITIONS[e],SEEDS):
        a,b=[checked(e,s,sp,case) for sp in SPLITS]
        total+=a[-1]+b[-1]
        eq(a[3],b[3])
        for sp,values in zip(SPLITS,(a,b)):
            base=checked(e,42,sp,case)
            eq(values[2],base[2])
            if e=='E52':eq(values[3],base[3])
            else:
                other=checked(e,s,sp,'Jitter')
                eq(other[3],values[3])
                eq(other[2][:,0],values[2][:,0])
                eq(other[0][:,:,0],values[0][:,:,0])
        if e=='E51':
            eq(a[2][:,:,:3],b[2][:,:,:3])
            eq(a[2][:,:,4:],b[2][:,:,4:])
        else:
            eq(np.sort(a[2]),np.sort(b[2]))
            assert (np.diff(b[2],axis=1)!=0).sum()==64
            for i in (0,3,6):eq(np.sort(a[2][:,i:i+3]),np.tile(np.arange(3),(32,1)))
    return total

def prepare(e):
    n,k,h=DIM[e]
    push=e=='E51'
    total=verify_design(e)
    data={}
    sparse={}
    paths=[]
    full=[]
    means=[]
    panels=[]
    contrasts=[]
    summary=[]
    status=[]
    setup=f'평가 {ES[e]}, 모델 42·43·44, 각 분할 {n:,}과제, K={k} H={h}, 회차 간 이력 유지. Cost·예산·위반율 정의 없음. 신규 업데이트 0.'
    ep=[f'# {e} · 전 회차','',setup,'','성공률과 누적 평균 성공률, 한 번 이상 성공한 과제 비율은 % 단위.']
    for case,sp in product(CONDITIONS[e],SPLITS):
        panels+=['',f'## {case} · {sp}','','|방법|누적 Return|성공 횟수 / 10|발견율 %|시드 42 Return|43|44|','|---|---:|---:|---:|---:|---:|---:|']
        paths.extend(raw(e,s,sp,case) for s in SEEDS)
        r,y=(np.stack([checked(e,s,sp,case)[i] for s in SEEDS]) for i in [0,1])
        for i,m in enumerate(arms(e)):
            sparse[case,sp,m]=int(y[:,i,:,:-1].any((0,2)).sum())
            data[case,sp,m]=np.stack([r[:,i].sum(-1),y[:,i].sum(-1)],-1)
            stats=metrics(r[:,i].reshape(-1,k),y[:,i].reshape(-1,k))
            panels.append(f"|{m}|{stats['cumulative_return'][-1]:.3f}|{stats['cumulative_success'][-1]:.3f}|{stats['discovered'][-1]:.2f}|"+'|'.join(f'{z:.3f}' for z in r[:,i].sum(-1).mean(-1))+'|')
            ep+=['',f'## {case} · {sp} · {m}','','|k|Return|성공률|누적 Return|누적 성공 횟수|누적 평균 성공률|발견율|','|---|---:|---:|---:|---:|---:|---:|']
            v=[metrics(rr,yy) for rr,yy in zip(r[:,i],y[:,i])]
            for t in range(k):
                record=dict(condition=case,split=sp,method=m,episode=t+1)
                means.append(dict(record,**{a:x[t] for a,x in stats.items()}))
                full.extend(dict(record,seed=s,**{a:x[t] for a,x in values.items()}) for s,values in zip(SEEDS,v))
                ep.append(f'|{t+1}|'+ '|'.join(f'{stats[q][t]:.3f}' for q in ('return','success','cumulative_return','cumulative_success','mean_success','discovered'))+'|')
    assert len(full)==(1320 if push else 780)
    pairs=[('FMZ',ref) for ref in ('FMBase','GaussianZ','DID','FMHold','FMReplay' if push else 'FMFixedNoise')]
    pairs+=[('FMZ',ref) for ref in (['Point','FMRandom'] if push else ['FMReplay','Point','FMRandom'])]
    pairs+=[('GaussianZ','GaussianBase'),('FMHold','FMBase'),('FMReplay','FMBase')]
    primary=CONDITIONS[e][0]
    j=1 if push else 0
    for case in CONDITIONS[e]:
        for i,(a,b) in enumerate(pairs):
            delta={}
            label='DID' if b=='DID' else f'{a} − {b}'
            for sp in SPLITS:
                def get(m):return data[case,sp,m]
                x=get(a)-get(b) if b!='DID' else get('FMZ')-get('FMBase')-get('GaussianZ')+get('GaussianBase')
                delta[sp]=x
                for s,t in zip(('all',*SEEDS),(x.mean(0),*x)):
                    low,high=ci(e,t)
                    record=dict(condition=case,split=sp,contrast=label,seed=s)
                    for ix,key in enumerate(('return','success_count')):
                        record.update({key:t[:,ix].mean(),key+'_low':low[ix],key+'_high':high[ix]})
                    contrasts.append(record)
            if case!=primary:continue
            rare=push and (sparse[case,'OOD','FMBase']<10 or (b in ('GaussianZ','DID') and sparse[case,'OOD','GaussianBase']<10))
            decision=assess(e,delta,rare) if i<5 else '보조'
            if i<5:status.append(decision)
            u=delta['OOD'][:,:,j]
            low,high=ci(e,u.mean(0))
            def fmt(x):return ' / '.join(f'{v:+.3f}' for v in x.mean((0,1)))
            summary.append(f"|{label}|{fmt(delta['ID'])}|{fmt(delta['OOD'])}|[{low:+.3f}, {high:+.3f}]|{(u.mean(1)>0).sum()}/3|{decision}|")
    specific='통과' if set(status)=={'통과'} else '기각' if '기각' in status else '미결'
    verdict=f'{primary} FMZ − FMBase {status[0]} · FM 고유 확대 {specific}'
    if push:
        desc='ML1 push-v3, 새 test 50개. ID는 원래 목표, OOD는 목표 x 절댓값 0.11–0.15. Jitter는 양쪽 모두 2회부터 시작 물체 x를 최대 2cm 이동한다. Fixed는 초기 위치 유지. 훈련 분포와 일치하는 시작은 Fixed다. E28 이력 MLP와 고정 Sawyer 제어기. Z는 성공 당시 추정한 목표 xy, Point는 Gaussian 평균이다. 공개 최대 보상 10은 성공을 알려준다. 명령 전체를 기록하고 첫 성공까지 중복 실행을 생략했다.'
        rule=f"주 지표는 10회 중 성공 수. OOD +0.5 이상, ID −0.25 이상, ID와 OOD 누적 조밀 Return 차이 모두 비음수. Jitter OOD에서 9회까지 한 시드라도 성공한 과제는 FM {sparse[primary,'OOD','FMBase']}/50, Gaussian {sparse[primary,'OOD','GaussianBase']}/50. 10개 미만이면 해당 대조는 희소로 미결. 과제 50개 단위 재표집."
    else:
        desc='Symbolic Alchemy 축 과제. ID는 섞인 축, OOD는 같은 축을 모은 순서다. 48개 규칙은 공통이다. E11의 축별 추정기와 각자 학습한 BC+PPO Student를 동결했다. 공개 전이와 양립하는 규칙 집합을 정확히 갱신한다. 입력은 32차원 토큰 16개 한 세트다. 보상 15를 받은 축에서만 성공을 기억한다. Replay는 같은 축의 정답 행동을 재사용하므로 다시 성공한다. FixedNoise는 훈련처럼 첫 잡음을 유지한다. 모델 간 차이에 정책 학습 차이가 포함된다.'
        rule='주 지표는 누적 Return. OOD +1 이상, ID −1 이상. 같은 난수를 공유한 48개 규칙을 먼저 평균하고 순서 32개를 재표집한다. +1은 한 회 추가 성공보다 작은 차이다.'
    lines=[f'# {e} · {TITLE[e]}','',f'**{verdict}**','',setup,'',desc,'',
           'Base는 매회 새 표본, Hold는 첫 성공 잡음으로 다시 추정, Random은 별도 잡음 고정, Z는 성공 입력 고정, Replay는 행동 재생이다. 전환은 성공 다음 회차부터 적용한다. FM Euler 16, 미발견 포함. DID는 FM의 Z−Base에서 Gaussian의 Z−Base를 뺀 값이다.',
           '',f'|{primary} 대조|ID ΔReturn / Δ성공 수|OOD ΔReturn / Δ성공 수|OOD 주 지표 95% 구간|개선 시드|판정|','|---|---:|---:|---:|---:|---|',*summary,
           '',rule+' 모델 평균 후 대응 재표집 2,000회. OOD 하한 양수 및 개선 시드 2개 이상도 필요하다. OOD 0 이하 또는 ID 한도 미달이면 기각, 나머지 미충족은 미결. FM 고유 확대에는 첫 다섯 대조가 모두 통과해야 한다. 새 학습 시드 불확실성은 포함하지 않는다.',
           '',f'평가 {total:,} '+('실제 제어 스텝.' if push else '논리 전이.'),
           '',f'[전 회차]({e}/episodes.md) · [시드별]({e}/by_seed.csv) · [대응 구간]({e}/contrasts.csv) · [설계 검토](../checks/E51-E52-design.md)',*panels,
           '',f'로컬 W&B {e} · {TITLE[e]}에서 ID/episode, OOD/episode 대비 cumulative_return, success, cumulative_success를 확인한다.']
    for name,rows in [('episodes',means),('by_seed',full),('contrasts',contrasts)]:
        csvout(out(e)/(name+'.csv'),rows)
    (out(e)/'episodes.md').write_text('\n'.join(ep)+'\n')
    report(e,lines,verdict,paths,lambda:jobs_reuse(e))

if __name__=='__main__':prepare(sys.argv[1])
