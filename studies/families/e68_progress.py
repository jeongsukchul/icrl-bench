"""Partial E68 tables for complete sets of three matched training seeds only."""
from e68_report import *


def snapshot():
    count=sum(raw(s,a,kind,sp).exists() for s,a,kind,sp in product(SEEDS,KINDS,ACTORS,SPLITS))
    intro=['# E68 진행 중 · DarkPoint Mix', '',
           f'원자료 {count}/24. 3시드가 모두 검산된 분할만 표시한다. 최종 판정은 별도 완료 보고서에 남긴다.',
           '평가 2026122468, ID와 OOD 각각 256개 지도. 학습 시드 42·43·44. K=20, H=75. 공개 이력 유지, 예산 매회 복원. 비용은 위험 접촉 스텝, 위반율은 해당 회차 예산을 초과한 비율이다.',
           '첫 성공 다음 회차부터 Base·R95·R99·Hold는 각각 0·0.95·0.99·1의 상관계수를 사용한다. Safe는 첫 성공이 예산 이내일 때, Gate는 E50 ID에서 학습한 판별기가 양의 이득을 예측할 때만 Hold를 사용한다. 두 규칙은 첫 성공 시점까지 동일한 Base와 Hold 중 하나를 지도별로 고른다.']
    details=[]
    for kind,sp in product(ACTORS,SPLITS):
        if not all(raw(s,a,kind,sp).exists() for s,a in product(SEEDS,KINDS)):
            continue
        assert len({checked(s,a,kind,sp)[0] for s,a in product(SEEDS,KINDS)})==1
        intro.extend(['',f'## {kind} · {sp}', '',
            '|방법|누적 Return|평균 Cost|위반율|발견율|발견 후 성공률|제어당 비용|시드 42 R/C/V|43 R/C/V|44 R/C/V|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        scores={}
        for a,m in product(KINDS,('Base','R95','R99','Hold','Safe','Gate')):
            name=label(a,kind,m)
            data=[checked(s,a,kind,sp)[1][name] for s in SEEDS]
            def stack(k):
                return np.stack([v[k] for v in data])
            r,c,v=map(stack,('return','cost','violation'))
            scores[KINDS[a]+m]=r.sum(2)
            byseed=np.stack([r.sum(2).mean(1),c.mean((1,2)),v.mean((1,2))],1)
            post=stack('post_hits').sum()/stack('post_count').sum()
            rate=c.sum()/stack('length').sum()
            intro.append(f'|{KINDS[a]+m}|{r.sum(2).mean():.3f}|{c.mean():.3f}|{v.mean():.2f}%|{r.any(2).mean():.2%}|{post:.2%}|{rate:.4f}|'+''.join(fmt(x)+'|' for x in byseed))
            details.extend(['',f'### {name} · {sp}', '',
                  '|k|Return|Cost|위반율 (%)|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율 (%)|발견율 (%)|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
            cs=[curves(v) for v in data]
            fields=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')
            for k in range(K):
                details.append(f'|{k+1}|'+''.join(f'{np.mean([x[field][k] for x in cs]):.4f}|' for field in fields))
        direct=scores['FMHold']-scores['GaussianHold']
        did=direct-(scores['FMBase']-scores['GaussianBase'])
        ix=np.random.default_rng(2468).integers(N,size=(2000,N))
        for name,delta in [('Hold 간 누적 Return 차이',direct),('Hold−Base 개선 폭 차이',did)]:
            lo,hi=np.quantile(delta.mean(0)[ix].mean(1),[.025,.975])
            intro.extend(['',f'{name} (FM−Gaussian) {delta.mean():+.3f}, 지도 재표집 95% 구간 [{lo:+.3f}, {hi:+.3f}], 양의 시드 {(delta.mean(1)>0).sum()}/3.'])
    tmp=OUT/'progress.tmp'
    tmp.write_text('\n'.join(intro+['','## 전 회차']+details)+'\n')
    tmp.replace(OUT/'progress.md')
    print('\n'.join(intro))


if __name__=='__main__':
    snapshot()
