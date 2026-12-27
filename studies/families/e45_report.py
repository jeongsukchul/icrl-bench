import numpy as np
from e45 import D,stats,rho
from shape_publish import package,report
from functools import lru_cache
S=range(42,45)
@lru_cache(None)
def load(s):return dict(np.load(D/f'E45-{s}.npz'))
def jobs45():
    for s in S:
        f=load(s)
        for m in ('fm','gaussian'):
            row={}
            for i,sp in enumerate(['ID','OOD']):
                for k,v in stats(f,i,m).items():row[sp+'/'+k]=float(v)
            row['Alchemy/rho1']=rho(f['al_z'],f['al_d'][:,0])
            row['Alchemy/rho3']=rho(f['al_z'],f['al_d'].mean(1))
            z=f['al_pair_z'][f['al_same']]
            tv=f['al_'+m][f['al_same']]
            assert len(z)>=10
            row['Alchemy/pairs']=len(z)
            row['Alchemy/TV']=float(tv.mean())
            row['Alchemy/correlation']=rho(z,tv)
            yield package('E45','Behavior geometry','Gaussian',m.upper() if m=='fm' else 'Gaussian',s,[row],
                          eval_seed=2026122445,protocol='20261219_behavior_geometry',frozen=True)
def ci(group,m):
    counts=np.random.default_rng(2026122445).multinomial(160,np.ones(160)/160,2000)
    ds=[]
    for s in S:
        f=load(s)
        w=f['strata'][f['split']==group]
        y=f[m][f['split']==group]
        def avg(i):
            a=(w<10)&(w%2==i)
            return (counts@(a*y).sum(1))/(counts@a.sum(1))
        ds.append(avg(1)-avg(0))
    return np.quantile(np.mean(ds,0),[.025,.975])
def build():
    jobs=list(jobs45())
    lines=['# E45 · Teacher의 표현 거리와 행동 오류','',
      '개발 지도 재사용 진단이다. 42–44, 평가 2026121791–95, ID와 OOD 각 160지도에서 6쌍씩 검사했다. 두 후보의 목표 절댓값과 위험 8개, 공개 마스크가 같고 목표 방향만 다르다. 첫 관측 26개, 코드 32개, E44와 같은 128개 표본이다. 초기 방향각만 바꾼 16개 관측은 미래 궤적을 뜻하지 않는다. 환경 전이와 학습 0.',
      '','## 통제 DarkPoint','',
      'ρ₀와 ρ₁₆은 latent 거리와 실제 첫 방향 및 공통 16방향의 행동 거리 간 Spearman이다. 표준화는 z 열별 보정 후 ρ₁₆이다. 현재 행동 거리가 작은 절반에서 십분위별로 z 거리 하위·상위 절반을 나눴다. 가까움과 멂은 각 240쌍의 행동 오차다. 두 정답 명령에 64개씩 최소 비용으로 배정한 좌표당 제곱오차를 썼다. 최근접 차이는 배정 수 제한을 풀었을 때다. 부분 ρ는 전체 쌍에서 목표 거리와 두 행동 거리의 순위를 선형 제거한 z 거리와 오차의 순위상관이다.','',
      '|조건|추정기|시드|ρ₀|ρ₁₆|표준화|가까움|멂|차이|최근접 차이|부분 ρ|',
      '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for i,sp in enumerate(['ID','OOD']):
        for m in ['FM','Gaussian']:
            rows=np.array([[r[0][sp+'/'+k] for k in ('rho0','rho16','normalized','near','far','delta','nearest_delta','partial')] for meta,r in jobs if meta['config']['method']==m])
            for s,v in zip([*S,'평균'],[*rows,rows.mean(0)]):
                lines.append(f'|{sp}|{m}|{s}|'+''.join(f'{x:.5f}|' for x in v))
            if not i and m=='FM':gate=int(((rows[:,1]<.85)&(rows[:,5]>0)).sum())
    verdict=f'{gate}/3 시드 · '+('오프라인 정렬 비교 기준 통과' if gate>=2 else '확대 보류')
    lines[1:1]=['',f'**{verdict}**. ID에서 ρ₁₆이 0.85 미만이고 먼 쪽 FM 오류가 더 커야 한다. 시드 2개 이상이 기준이다. 행동 오류와 거리의 동반 변화가 압축의 인과 효과를 보장하지 않는다.']
    lines+=['','지도 단위 2,000회 재표집, 원래 층 고정, 학습 시드는 고정한 평균 차이 95% 구간이다.']
    for i,sp in enumerate(['ID','OOD']):
        for m in ['fm','gaussian']:
            lo,hi=ci(i,m)
            lines.append(f'- {sp} {m} [{lo:.5f}, {hi:.5f}]')
    lines+=['','## Alchemy','',
            'Teacher 1개, 48개 부호 순열, 규칙 쌍 1,128개. 첫 축 최적 물약이 같은 168쌍 모두 다른 축 하나 이상에서 행동이 달라진다. E44의 2후보 중 첫 축 최적 행동이 같은 경우만 Student 오류를 계산했다. E44의 FM용 집합 정책을 고정하고 첫 축에서 추정기별 16표본 8묶음의 평균 행동확률을 Teacher 혼합과 비교했다. 학습된 제어 정책에는 혼합 모방과 다른 목적이 있어 TV가 성과를 뜻하지 않는다.',
            '','|추정기|시드|1축 ρ|3축 ρ|검사 쌍|TV|거리와 TV의 ρ|','|---|---|---:|---:|---:|---:|---:|']
    for meta,r in jobs:
        c=meta['config']
        lines.append(f"|{c['method']}|{c['seed']}|"+''.join(f"{r[0]['Alchemy/'+k]:.4f}|" for k in ['rho1','rho3','pairs','TV','correlation']))
    lines+=['','[설계 검토](../checks/E45-design.md) · [오차와 후보별 원자료](../raw/) · [선행 진단](E44.md)','W&B에서 ID/delta, OOD/delta, ID/rho16, OOD/partial, Alchemy/TV를 비교한다.']
    report('E45',lines,verdict,[D/f'E45-{s}.npz' for s in S],jobs45)
if __name__=='__main__':build()
