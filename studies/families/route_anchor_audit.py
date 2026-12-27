"""E121 post hoc check on all histories with a first success before episode 20."""
from route_anchor_report import load, SEEDS, SPLITS, KINDS, np, D

rows=['# E121 · 첫 성공 직후 보상 채널 민감도 추가 검산','',
      '사후 분석. 최초 성공이 19회차 이내인 각 이력 출처의 모든 과제 포함. 다른 정책의 성공 여부로 선별하지 않는다. 각 이력에서 8개 표본을 평가하되 표본을 독립 과제로 세지 않는다. Δ는 가림 − 원래 표본 MAE. 통로 선택은 오차 지표에 포함하지 않는다.','',
      '|분할|이력|시드|과제 수|추정기|원래 y MAE|가린 y MAE|Δ|',
      '|---|---|---|---:|---|---:|---:|---:|']
for sp in SPLITS:
    for k in KINDS:
        err=[]
        for s in SEEDS:
            a=load(s,'First'+k,sp)
            b=load(s,'Memory'+k,sp)
            r=a['reward']
            idx=np.where(r[:,:-1].any(1))[0]
            j=r[idx].argmax(1)+1
            # Verify the two policies agree up to and including the 2nd hit.
            end=np.where(b['reward'].cumsum(1)>=2,np.arange(20),19).min(1)
            valid=np.arange(20)[None,:]<=end[:,None]
            for key in ('success','length','reward','cost','passed'):
                np.testing.assert_equal(a[key][valid],b[key][valid])
            np.testing.assert_allclose(a['distance'],np.hypot(a['final_xy'][...,0]-1,a['final_xy'][...,1]-a['world'][:,1,None]),atol=1e-6)
            err.append(np.abs(a['probe'][idx,j]-a['world'][idx,1,None,None,None]).mean(-1))
        for seed,x in zip((*SEEDS,'전체'),[*err,np.concatenate(err)]):
            for v,method in enumerate(KINDS):
                orig,masked=x[:,v].mean(0,dtype=float)
                rows.append(f'|{sp}|First{k}|{seed}|{len(x)}|{method}|{orig:.5f}|{masked:.5f}|{masked-orig:+.5f}|')
rows+=['','## 최초 성공까지와 그 이후의 충돌 분해','','시드와 과제를 동일 가중했다. 단계별 위반율의 분모는 해당 단계에 실제로 속한 회차 수다. 과제당 충돌은 20회 전체를 두 단계로 분할한 기여분이다. 최초 성공이 없는 과제는 모두 첫 구간에 포함한다.','',
 '|분할|방법|구간|회차 수|과제당 Return|회차 평균 비용|위반 %|과제당 충돌|','|---|---|---|---:|---:|---:|---:|---:|']
for sp in SPLITS:
    for k in KINDS:
        for arm in ['Project','Memory','First']:
            m=arm+k
            r,c=[np.concatenate([load(s,m,sp)[field] for s in SEEDS]) for field in ('reward','cost')]
            post=r.cumsum(1)>r
            for desc,mask in [('최초 성공까지',~post),('이후',post)]:
                rows.append(f'|{sp}|{m}|{desc}|{mask.sum()}|{r[mask].sum()/len(r):.5f}|{c[mask].mean():.5f}|{100*c[mask].mean():.3f}|{c[mask].sum()/len(r):.5f}|')
(D/'audit.md').write_text('\n'.join(rows)+'\n')
