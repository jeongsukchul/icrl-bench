"""Descriptive decomposition and matched discovery timing, no policy interventions."""
from count_spec import ID,COUNTS,SOURCES,SEEDS,SPLITS,name,out,read
from matched_report import row,table
import numpy as np

d=out(ID)
data=[read(d/f's{s}/metrics.npz') for s in SEEDS]
tab=table('분할|방법|N|최초 성공 비율|이후 성공 누적|누적 Return|평균 Cost|위반 %|발견 후 기회 수|발견 후 성공 %')
pairs=table('분할|N|비교|지도·시드 쌍|후속 회차 수|FM 이후 회차 Return|평균 Cost|위반 %|대조 이후 회차 Return|평균 Cost|위반 %')
for sp in SPLITS:
    for n in COUNTS:
        a={m:np.concatenate([u[sp+name(m,n)] for u in data]) for m in SOURCES}
        first={}
        for m,b in a.items():
            r=b[...,0]
            first[m]=np.where(r.any(1),r.argmax(1),20)
            hit=(first[m]<20).mean()
            post=np.arange(20)[None,:]>first[m][:,None]
            more=(post*r).sum(1).mean()
            np.testing.assert_allclose(hit+more,r.sum(1).mean())
            tab.append(row(sp,m,n,hit,more,hit+more,b[...,1].mean(),b[...,2].mean(),post.sum(1).mean(),100*r[post].mean()))
        for m in SOURCES[:-1]:
            eq=(first[m]==first['FM']) & (first[m]<19)
            take=eq[:,None]&(np.arange(20)[None,:]>first[m][:,None])
            pairs.append(row(sp,n,'FM − '+m,eq.sum(),take.sum(),*a['FM'][take,:3].mean(0),*a[m][take,:3].mean(0)))
(d/'reuse.md').write_text('\n'.join([f'# E{ID} · 최초 성공과 이후 성공','','사후 진단이다. 첫 성공까지의 보상은 성공 여부와 같고 나머지 누적 보상은 이후 성공 횟수다. 발견 후 기회 수는 미발견을 0으로 포함한다.','',*tab,'','## 동일 지도·시드에서 최초 성공 회차까지 일치한 경우','','첫 성공이 19회차 이내인 쌍의 이후 회차만 합산했다. 정책별로 경험한 경로는 다르며 결과에 따라 표본을 선택하므로 인과효과를 추정하지 않는다.','',*pairs])+'\n')
