"""Show both cost and violation intervals in the primary contrasts."""
from count_spec import ID,SEEDS,SOURCES,SPLITS,name,SMALL,read,out
from count_report import paired_bootstrap
from matched_report import table,row
import numpy as np

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
pairs={}
for sp in SPLITS:
    for m in SOURCES:
        if m=='TrainPrior':continue
        pairs[(sp,m)]=np.mean([np.stack([u[sp+name(m,n)][:,-1,3:]-
                  u[sp+name('TrainPrior',n)][:,-1,3:] for u in data]) for n in SMALL],axis=0)
tab=table('분할|방법 − TrainPrior|Δ누적 Return|구간|Δ평균 Cost|구간|Δ위반 %p|구간 %p')
for (sp,m),(v,b) in paired_bootstrap(pairs).items():
    lo,hi=np.quantile(b,[.00625,.99375],axis=0)
    fields=[]
    for j in [0,2,3]:
        fields.extend([v[:,j].mean(),f'[{lo[j]:+.5f}, {hi[j]:+.5f}]'])
    tab.append(row(sp,m,*fields))
(d/'safety.md').write_text('\n'.join([f'# E{ID} · N2·4·8 균등 평균의 안전 기준 판정','','동일 평가 지도와 학습 시드를 짝지어 교차 재표집했다. 구간은 양측 98.75%다.','',*tab])+'\n')
