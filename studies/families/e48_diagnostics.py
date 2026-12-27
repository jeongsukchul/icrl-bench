"""Descriptive checks on the realized E48 codes. No new draws."""
from e48_summary import *
def probes():
    rows=[]
    scales=[]
    for s in SEEDS:
        a,b=(dict(np.load(raw(g,s))) for g in GROUPS)
        pre=np.concatenate([a['stats'],b['stats']])[...,4]+1
        z=np.concatenate([a['startz'],b['startz']]).astype(float)
        act=np.concatenate([a['first'],b['first']])
        assert np.array_equal(a['scale'],b['scale'])
        np.testing.assert_allclose(z[0],np.repeat(z[0,:,:,0:1],20,axis=2),atol=1e-6)
        for side,sp in enumerate(SPLITS):
            idx=(np.arange(N)//32%2)==side
            single=(pre&(pre-1))==0
            for j,m in enumerate(MODES):
                known=single[j,idx]&single[2,idx]
                err=z[j,idx]-z[0,idx]
                ae=np.linalg.norm(act[j,idx]-act[0,idx],axis=-1)
                n=known.sum(-1)
                mu=(known[...,None]*err).sum(-2)/np.maximum(n[...,None],1)
                mse=np.mean(err[known]**2)
                scatter=np.mean(((err-mu[:,:,None,:])[known])**2)
                center=np.average(np.square(mu).mean(-1).ravel(),weights=n.ravel())
                np.testing.assert_allclose(mse,center+scatter,atol=1e-10)
                rows.append(dict(seed=s,split=sp,method=m,episodes=known.sum(),MSE=mse,center=center,
                                 scatter=scatter,act_L2=ae[known].mean(),clip_frac=(abs(z[j,idx][known])>=1).mean()))
            x=np.concatenate([(abs(a['goals'][idx,0])-.7)*4,a['hazards'][idx].reshape(-1,16)/1.5],1)
            p=dict(np.load(frozen(s)))
            mask=(np.arange(1,16)[:,None]&(1<<np.arange(4)))>0
            xx=np.concatenate([np.repeat(x[:,None],15,axis=1),np.broadcast_to(mask,(160,15,4))],-1)
            for j in range(3):
                xx=xx@p[f'Point{j}w']+p[f'Point{j}b']
                if j<2:xx=xx/(1+np.exp(-xx))
            true=(z[0,idx,:,0]-p['mean'])/p['std']
            mse=np.square(xx[:,:,None]-true[:,None]).mean(-1)
            target=(mse*mask[None]).sum(2)/mask.sum(1)
            for n in range(1,5):
                ix=mask.sum(1)==n
                scale=a['scale'][idx][:,ix]
                scales.append(dict(seed=s,split=sp,count=n,scale=scale.mean(),pred_mse=(scale**2).mean(),
                                   point_mse=target[:,ix].mean(),floor=(scale<=.05001).mean(),cap=(scale>=1.99999).mean()))
    csvout(O/'spread.csv',rows)
    csvout(O/'scale.csv',scales)
    lines=['# E48 · 추정 오차와 산포','',
           '회차 시작에 각 방법과 기준 FM 모두 후보가 하나인 경우에 한정했다. 모델·지도·방향별로 해당 회차 표본의 중심과 Teacher 사이 좌표 평균 제곱오차, 중심 주위 산포를 구해 회차 수로 가중했다. 시작하는 자세가 변하므로 행동 오차는 매번 같은 회차의 Teacher와 비교했다. 조건마다 다른 경로를 거치므로 전체 과제에 대한 인과 효과와 구분한다. 0 산포도 정답 복원을 보장하지 않는다.','',
           '[시드별 오차](spread.csv) · [시드별 척도](scale.csv) · [회차별 결과](episodes.md)']
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|방법|확정된 공통 회차|코드 MSE|중심 오차|산포|첫 행동 L2|클립 경계 비중|','|---|---:|---:|---:|---:|---:|---:|']
        for m in MODES:
            r=[v for v in rows if v['split']==sp and v['method']==m]
            w=[v['episodes'] for v in r]
            vals=[np.average([v[key] for v in r],weights=w) for key in ['MSE','center','scatter','act_L2','clip_frac']]
            lines.append(f'|{m}|{sum(w)}|'+''.join(f'{v:.5f}|' for v in vals))
        lines+=['','### 예측 척도 검산','',
                '고정된 평가 지도의 가능한 모든 마스크를 후보 수별로 동일 가중했다. Point 동결 출력에 대한 오차는 학습용 표준화 좌표에서 허용 목표를 균등하게 놓고 구했다. s² 평균이 실제 Point MSE보다 작으면 이 분포에서는 과소 추정한다.','',
                '|후보|평균 s|평균 s²|Point MSE|하한 비중|상한 비중|','|---|---:|---:|---:|---:|---:|']
        for n in range(1,5):
            r=[v for v in scales if v['split']==sp and v['count']==n]
            lines.append(f'|{n}|'+''.join(f'{np.mean([v[key] for v in r]):.5f}|' for key in ['scale','pred_mse','point_mse','floor','cap']))
    (O/'diagnostics.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':probes()
