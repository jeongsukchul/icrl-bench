"""Partial E68 tables for complete sets of three matched training seeds only."""
from e68_report import *


def snapshot():
    count=sum(raw(s,a,kind,sp).exists() for s,a,kind,sp in product(SEEDS,KINDS,ACTORS,SPLITS))
    intro=['# E68 in progress · DarkPoint Mix', '',
           f'Raw data {count}/24. Only splits with all 3 seeds verified are shown. The final verdict is left to a separate completion report.',
           'Evaluation 2026122468, 256 maps each for ID and OOD. Training seeds 42·43·44. K=20, H=75. Public history kept, budget restored every episode. Cost is hazard-contact steps, and violation rate is the fraction exceeding the budget of that episode.',
           'From the episode after the first success, Base·R95·R99·Hold use correlation coefficients 0·0.95·0.99·1 respectively. Safe uses Hold only when the first success is within budget, and Gate only when the classifier trained on E50 ID predicts a positive gain. Both rules pick, per map, one of Base and Hold, which are identical up to the first success.']
    details=[]
    for kind,sp in product(ACTORS,SPLITS):
        if not all(raw(s,a,kind,sp).exists() for s,a in product(SEEDS,KINDS)):
            continue
        assert len({checked(s,a,kind,sp)[0] for s,a in product(SEEDS,KINDS)})==1
        intro.extend(['',f'## {kind} · {sp}', '',
            '|Method|Cumulative Return|Mean Cost|Violation rate|Discovery rate|Success rate after discovery|Cost per control|Seed 42 R/C/V|43 R/C/V|44 R/C/V|',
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
                  '|k|Return|Cost|Violation rate (%)|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate (%)|Discovery rate (%)|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
            cs=[curves(v) for v in data]
            fields=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')
            for k in range(K):
                details.append(f'|{k+1}|'+''.join(f'{np.mean([x[field][k] for x in cs]):.4f}|' for field in fields))
        direct=scores['FMHold']-scores['GaussianHold']
        did=direct-(scores['FMBase']-scores['GaussianBase'])
        ix=np.random.default_rng(2468).integers(N,size=(2000,N))
        for name,delta in [('Cumulative Return difference between Holds',direct),('Difference in Hold−Base improvement',did)]:
            lo,hi=np.quantile(delta.mean(0)[ix].mean(1),[.025,.975])
            intro.extend(['',f'{name} (FM−Gaussian) {delta.mean():+.3f}, 95% map-resampling interval [{lo:+.3f}, {hi:+.3f}], positive seeds {(delta.mean(1)>0).sum()}/3.'])
    tmp=OUT/'progress.tmp'
    tmp.write_text('\n'.join(intro+['','## All episodes']+details)+'\n')
    tmp.replace(OUT/'progress.md')
    print('\n'.join(intro))


if __name__=='__main__':
    snapshot()
