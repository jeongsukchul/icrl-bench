"""Exploratory diagnostic on saved evaluations, never used for candidate scoring."""
import numpy as np
from allmax_spec import ID, SOURCES, SEEDS, SPLITS, out, raw, read
from matched_report import table, row

tab=table('분할|방법|첫 성공 이후 여부|회차 수|회차 Return|평균 Cost|위반 %|고유 통로 수|정답 통로 누락 %|채택 통로 오류 %|채택 y 절대오차')
for sp in SPLITS:
    for m in SOURCES:
        runs=[read(raw(ID,s,m,sp)) for s in SEEDS]
        def fetch(k):return np.concatenate([d[k] for d in runs])
        r,c,z,draws,world=map(fetch,('reward','cost','selected','draws','world'))
        g=draws[...,0]
        post=r.cumsum(1)>r
        for label,mask in [('이전 및 최초 성공',~post),('이후',post)]:
            stats=[r,c,100*c,1+np.count_nonzero(np.diff(np.sort(g,axis=2),axis=2),axis=2),
                   100*(g!=world[:,0,None,None]).all(2),100*(z[...,0]!=world[:,0,None]),
                   np.abs(z[...,1]-world[:,1,None])]
            tab.append(row(sp,m,label,mask.sum(),*[x[mask].mean(dtype=float) for x in stats]))
(out(ID)/'posthoc.md').write_text('\n'.join(['# E156 · 발견 전후 후보 구성 (사후 분석)','',
    '각 정책의 첫 성공 회차까지와 그 이후를 구분한다. 성공하지 않은 지도는 전부 전자에 포함된다. 회차 수로 가중했다. 실제 지도는 평가가 끝난 후 진단에만 사용했다. 방법마다 발견한 지도와 시점이 달라 인과효과를 식별하지 않는다.','',*tab])+'\n')
