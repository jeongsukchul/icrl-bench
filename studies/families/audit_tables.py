"""Render the paired comparisons, splits and seed checks for the retrospective report."""
import pandas as pd
from audit_cross_task import D, f
s=pd.read_csv(D/'scores.csv')
b=pd.read_csv(D/'deltas.csv')
r=pd.read_csv(D/'ranks.csv')
p=pd.read_csv(D/'probes.csv')
sens=pd.read_csv(D/'sensitivity.csv')
fmt=lambda x:'—' if pd.isna(x) else f'{x:,.3f}'
gap=lambda x:'—' if pd.isna(x) else f'{x:+,.3f}'
def triplet(row):
    if pd.isna(row.C):return f'{fmt(row.R)} / {row.S:.2f}%'
    return f'{fmt(row.R)} / {row.C:.3f} / {row.V:.2f}% / {row.S:.2f}%'
def ci(a,b):
    if pd.isna(a):return '—'
    return f'[{gap(a)}, {gap(b)}]'
l=['# 과제별 근거와 시드 민감도','',
   '[요약과 해석](README.md) · [전체 회차 비교 도구](viewer.html) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
   '안전 과제는 누적 Return / 평균 Cost / 회차 위반율 / 평균 성공률, 그 밖은 누적 Return / 평균 성공률. 에피소드 간 이력 유지. 이력 길이, 표본 수, 제어기, 정답 입력 여부가 다른 변형은 구분해서 해석한다. Truth와 Expert는 특권 진단, SawyerFM은 수작업 제어기다. 시드 순서 42·43·44. 대조별 차이는 앞 방법에서 뒤 방법을 뺀 값이다.',
   '','세계 구간은 모델 세 개를 고정한 대응 재표집이다. 교차 구간은 시드와 세계를 각각 복원 추출했으며 각 조합의 모든 회차를 유지한다. 4,000회 2.5~97.5 백분위이며 Alchemy는 48규칙 단위다. 시드 t 구간은 시드별 차이 3개의 표본표준편차를 이용한 별도 민감도 분석이다. 세 구간 모두 다중 비교 보정 전이며 원판정을 대체하지 않는다. LOO 범위는 시드 하나를 제외한 세 평균의 범위다.','']
pairs=[('ASTEROIDFull','DPTFull'),('FM1Full','Gaussian1Full'),('FM1Full','PointFull'),('FM8Full','Gaussian8Full'),('FMStudent','FM1Full'),('FM1FullZ','FM1Full'),('FM1FullHold','FM1Full'),('BCFM','FMStudent'),('AdaptFM','BCFM'),('VisitFM','AdaptFM'),('EstFM','AdaptFM'),('EstFM','VisitFM'),('AdaptFM','AdaptGaussian'),('VisitFM','VisitGaussian'),('EstFM','EstGaussian'),('EstFM','EstPoint'),('TruthStudent','FMStudent'),('TruthAdapt','AdaptFM')]
for i,e in f.ENV.items():
    name,n,k,h,*_=f.TASKS[e]
    parent=f.PARENTS[i]
    done=(D.parent/f'E{i}.md').exists() and len(s[(s.id==i)&(s.method=='EstFM')])
    exps=[e,parent]+([i] if done else [])
    link=' · '.join(f'[E{x}](../E{x}.md) [회차](../E{x}/episodes.md)' for x in exps)
    l+=['',f'## {name}  ·  E{i}', '',f'평가 {f.eval_seed(e)} · 분할별 {n} · K={k} · H={2 if i==111 else h} · '+link,'']
    if not done:l+=['신규 평가 검산 전. 기존 원자료만 표시한다.','']
    else:l+=[next(x for x in (D.parent/f'E{i}.md').read_text().splitlines() if '원판정 ' in x),'']
    l+=['|방법|ID|OOD|OOD Return 42 / 43 / 44|OOD 발견 %|발견 후 성공 %|성공 / 실패 회차당 보상|','|---|---:|---:|---:|---:|---:|---:|']
    q=s[s.id==i]
    t=q.set_index(['split','method','seed'])
    for m in q.method.unique():
        a=t.loc['ID',m,'mean'];o=t.loc['OOD',m,'mean']
        z=' / '.join(fmt(t.loc['OOD',m,str(seed)].R) for seed in f.SEEDS)
        l+=[f'|{m}|{triplet(a)}|{triplet(o)}|{z}|{fmt(o.D)}|{fmt(o.post)}|{fmt(o.hitR)} / {fmt(o.missR)}|']
    l+=['','### OOD 차이와 불확실성','',
        '|A − B|ΔR 42 / 43 / 44|평균 ΔR|ΔCost / Δ위반%p|Δ성공%p|세계 구간|교차 구간|시드 t 구간|LOO 범위|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x,y in pairs:
        u=b[(b.id==i)&(b.split=='OOD')&(b.A==x)&(b.B==y)]
        if u.empty:continue
        z=u.iloc[0]
        l+=[f'|{x} − {y}|{gap(z.s42)} / {gap(z.s43)} / {gap(z.s44)}|{gap(z.delta)}|{gap(z.dCost)} / {gap(z.dViolation)}|{gap(z.dSuccess)}|{ci(z.worldLo,z.worldHi)}|{ci(z.crossLo,z.crossHi)}|{ci(z.seedLo,z.seedHi)}|{ci(z.looMin,z.looMax)}|']
    l+=['','훈련 이력 진단은 회차 시작점 8개 이력 × 64표본을 사용했다. 단일 축 KDE의 봉우리 비율을 전체 분포의 다봉성으로 해석할 수 없다. 에너지 비율은 초기 자기 방문 훈련 이력에서 독립 표본 두 개가 유도하는 행동 차이 제곱을 기존 Adapt와 비교한 시드 중앙값이다.','',
    '|추정기|표본 MSE|잠재 다봉 %|행동 다봉 %|행동 분산|Visit / Adapt 에너지|Est / Adapt 에너지|','|---|---:|---:|---:|---:|---:|---:|']
    for g in ('Gaussian','FM'):
        a=p[(p.task==name)&(p.method==g+'1Full')].mean(numeric_only=True)
        def ratio(x):return fmt(sens[(sens.id==i)&(sens.method==x+g)].ratio.median())
        l+=[f"|{g}|{fmt(a.sample_mse)}|{100*a.latent_peak_fraction:.2f}|{100*a.action_peak_fraction:.2f}|{a.action_variance:.4g}|{ratio('Visit')}|{ratio('Est')}|"]
(D/'evidence.md').write_text('\n'.join(l)+'\n')
