"""Exploratory fixed-cohort analysis at equal lags since the first hit."""
from route_memory_report import D,load,SEEDS,SPLITS,KINDS,np
def build():
    lines=['# 첫 성공 이후 고정 집단의 변화 · 사후 진단','',
           'E120 학습 42·43·44, 평가 2026122478. ID·OOD 각 256과제, K20 H75, 전체 이력 유지, 매회 예산 0. 두 방법이 모두 10회차까지 성공한 시드와 과제 쌍으로 고정한다. 방법별 첫 성공 시점 τ를 기준으로 비교하며 절대 회차가 다를 수 있다. 실패 뒤에도 포함한다. 선택된 집단이므로 전체 성능 판정에는 쓰지 않는다.',
           '통로 쪽 오차는 y 추정치에서 실제 목표 y를 뺀 값에 실제 통로 중심 방향 부호를 곱한다. 양수이면 통로 쪽으로 치우쳤다. 진단에만 정답을 쓴다.','',
           '|분할|방법|과제×시드|τ 이후|회차 Return|평균 비용|위반 %|시간 만료 %|y MAE|통로 쪽 오차|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for sp in SPLITS:
        def arr(m,k):return np.stack([load(s,m,sp)[k] for s in SEEDS])
        tau={k:np.where(arr('Project'+k,'success'),np.arange(20),20).min(-1) for k in KINDS}
        i,w=np.where(np.maximum(*tau.values())<10)
        for kind in KINDS:
            for arm in ('Project','Memory'):
                m=arm+kind
                world=arr(m,'world')[i,w]
                direction=np.sign((world[:,0]-1)*.6-world[:,1])
                for lag in [1,2,3,5,10]:
                    index=(i,w,tau[kind][i,w]+lag)
                    r,c=[arr(m,key)[index].mean() for key in ('reward','cost')]
                    err=arr(m,'z')[index][:,3]-world[:,1]
                    lines.append(f'|{sp}|{m}|{len(i)}|{lag}|{r:.4f}|{c:.4f}|{c*100:.2f}|{100*(1-r-c):.2f}|{abs(err).mean():.4f}|{(err*direction).mean():+.4f}|')
    (D/'lag.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':build()
