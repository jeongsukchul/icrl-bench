"""Exploratory FM contrasts. Reuse the paired resampling scheme, no new decision rules."""
import numpy as np
from count_spec import COUNTS, SMALL, SEEDS, SPLITS, SOURCES, ID, read, out, name
from count_report import paired_bootstrap
from matched_report import table,row

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
pairs={}
for sp in SPLITS:
    for m in SOURCES:
        if m=='FM':continue
        def diff(n):
            return np.stack([u[sp+name('FM',n)][:,-1,3:]-u[sp+name(m,n)][:,-1,3:] for u in data])
        low=np.mean([diff(n) for n in SMALL],axis=0)
        high=np.mean([diff(n) for n in (32,64)],axis=0)
        for label,x in [('4',diff(4)),('2·4·8',low),('32·64',high),('작은 예산 − 큰 예산',low-high)]:
            pairs[(sp,m,label)]=x
tab=table('분포|FM 대비 대상|후보 수|FM − 대상 ΔReturn|98.75% 구간|Δ평균 Cost|Δ위반 %p|위반 구간 %p|양수 시드|시드별 ΔReturn')
for (sp,m,n),(v,b) in paired_bootstrap(pairs).items():
    lo,hi=np.quantile(b,[.00625,.99375],axis=0)
    r,_,c,w=v.mean(0)
    tab.append(row(sp,m,n,r,f'[{lo[0]:+.4f}, {hi[0]:+.4f}]',c,w,f'[{lo[3]:+.4f}, {hi[3]:+.4f}]',
                   int((v[:,0]>0).sum()),', '.join(f'{x:+.4f}' for x in v[:,0])))
(d/'secondary.md').write_text('\n'.join([f'# E{ID} · FM과 각 대조군의 예산별 차이','',f'FM과 Gaussian의 N4, 작은 예산과 차이의 변화는 사전 지정된 보조 비교다. 나머지는 기술 통계다. 각 구간은 재표집 8000회, {len(SEEDS)}개 시드 및 256개 지도 대응을 유지했다.','',*tab])+'\n')
