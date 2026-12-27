"""E47. Keep each hidden sign and episode paired within the public-map cluster."""
from e47_report import *
def panel(a,m,sp):
    return {k:np.stack([values(a,s,m,sp)[k] for s in SEEDS]) for k in ('return','cost','violation')}
@lru_cache(None)
def summary(a,m,sp):
    p=panel(a,m,sp)
    return np.stack([p['return'].sum(-1),p['cost'].mean(-1),p['violation'].mean(-1)],-1)
def prefix(a,m,sp):
    return {k:np.mean([curve(a,s,m,sp)[k] for s in SEEDS],0) for k in curve(a,42,m,sp)}
def diff(a,m,sp,ref='BC',other=None):
    d=summary(a,m,sp)-summary(ref,other or m,sp)
    return d.mean((0,1,2)),d.mean((1,2))
def boot(d):
    rng=np.random.default_rng(2026124748)
    x=d.mean((0,2)).reshape(5,32,3)
    idx=rng.integers(0,32,(2000,5,32))
    return np.quantile(x[np.arange(5)[None,:,None],idx].mean((1,2)),[.025,.975],axis=0)
def show(v):
    r,c,b=v
    return f'{r:.3f} / {c:.3f} / {b:.2f}%'
def dump():
    ref=None
    total=0
    for a,s in KEYS:
        y,b,env=load(a,s)
        if ref is None:ref=env
        assert ref==env
        total+=int(y[...,2].sum())
    return total

def episode_tables():
    lines=['# E47 · Full-episode adaptation curves','', 'Rows are the equal-weight mean of 3 model seeds. Episode violation is the fraction of episodes exceeding the original per-map budget. Cumulative violation has all completed episodes up to k as its denominator. Discovered is the fraction of tasks that succeeded at least once by k. Confirmed is the fraction of tasks with a single public candidate.']
    rawrows=[]
    agg=[]
    for sp in SPLIT:
        lines+=['',f'## {sp}']
        for a,m in product(ARMS,MODES):
            lines+=['',f'### {sp} · {a} · {m}','','|k|Return|Cost|Violation %|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation %|Discovered %|Confirmed %|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            d=prefix(a,m,sp)
            for i in range(20):
                row=dict(split=sp,arm=a,method=m,episode=i+1,**{k:v[i] for k,v in d.items()})
                agg.append(row)
                lines.append(f'|{i+1}|'+''.join(f'{row[k]:.4f}|' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','resolved')))
            for s in SEEDS:
                u=curve(a,s,m,sp)
                for i in range(20):
                    rawrows.append(dict(split=sp,arm=a,method=m,seed=s,episode=i+1,**{k:v[i] for k,v in u.items()}))
    write_csv('by_seed.csv',rawrows)
    write_csv('episodes.csv',agg)
    (O/'episodes.md').write_text('\n'.join(lines)+'\n')
def main():
    total=dump()
    episode_tables()
    contrasts=[]
    for sp in SPLIT:
        for a,m in product(ARMS,MODES):
            delta=summary(a,m,sp)-summary('BC',m,sp)
            low,hi=boot(delta)
            means=delta.mean((0,1,2))
            for i,metric in enumerate(['cumulative_return','mean_cost','cumulative_violation_pp']):
                contrasts.append(dict(split=sp,arm=a,method=m,baseline='BC',metric=metric,
                                      delta=means[i],lower=low[i],upper=hi[i]))
    write_csv('contrasts.csv',contrasts)
    d=np.stack([diff('Multi','FM',sp)[0] for sp in SPLIT])
    wins=np.array([(diff('Multi','FM',sp)[1][:,0]>0).sum() for sp in SPLIT])
    safe=(d[:,1]<=.5).all() and (d[:,2]<=1.).all()
    candidate=(d[:,0]>=.5).all() and (wins>=2).all() and safe
    verdict='candidate for follow-up validation' if candidate else 'current configuration rejected' if (d[:,0]<=0).all() or not safe else 'inconclusive'
    lines=['# E47 · Rollout evaluation of the Teacher and Student aligned to action','',f'**The primary verdict is {verdict}**. The paired difference between Multi FM and BC FM was pre-registered. Both splits require cumulative Return of +0.5 or more, improvement in 2 or more seeds, mean Cost increase ≤0.5 and violation rate increase ≤1%p. It is rejected if neither split shows reward improvement or the safety limit is exceeded. Everything else is inconclusive.','',
           '[Full 20-episode curves](E47/episodes.md) · [Per-seed CSV](E47/by_seed.csv) · [Summary of per-map paired differences](E47/contrasts.csv) · [Raw data](../raw/)','',
           '## Controlled DarkPoint','',
           f'Models 42·43·44, new evaluation 2026124701–05. Per seed, 32 maps each for ID and OOD with 4 goal directions, 160 maps and 640 tasks per split. K=20, H=75, at most 5 physics checks per action. {total:,} evaluation control steps, training 0. The goal and hazard layout are fixed, and the pose and initial budget are reset every episode. The set of goal directions compatible with the observations is kept across episodes. The goal absolute value on each axis is ID 0.55–0.88, OOD 0.94–1.16.',
           'The Teacher encodes the true goal and hazards. Original is the PPO-Lag model used in E46. BC and the other four variants were distilled offline at the start pose only. Single and Multi align z over one direction and 16 directions respectively. Cost mixes in the expected cost distance. Local aligns the internal actor representation per observation.',
           'Exact encodes one hypothesis drawn uniformly from the admissible goals. The three Students estimate from the public goal absolute values, 8 hazards and remaining mask. They update once at the start of every episode or when the candidates change. The estimator keeps being used even once narrowed to one. A single sample is drawn with FM Euler 16. All actions are the tanh mean. This is distinct from past evaluations with true-code switching and action noise.',
           '', 'Each cell is the 20-episode **cumulative Return / mean Cost / episode violation rate**. Each reaching episode scores 1 point. Cost is the number of hazard-contact physics steps, and a violation is an episode whose Cost exceeds the budget of that map.']
    for i,sp in enumerate(SPLIT):
        lines+=['',f'## {sp}','','|Representation|Teacher|Exact|Point|Gaussian|FM|','|---|---:|---:|---:|---:|---:|']
        for a in ARMS:
            lines.append('|'+a+'|'+''.join(show(summary(a,m,sp).mean((0,1,2)))+'|' for m in MODES))
        lines+=['','|Seed|BC Teacher|Multi Teacher|BC FM|Multi FM|','|---|---:|---:|---:|---:|']
        for j,s in enumerate(SEEDS):
            lines.append(f'|{s}|'+''.join(show(summary(a,m,sp)[j].mean((0,1)))+'|' for m in ('Teacher','FM') for a in ('BC','Multi')))
        v=summary('Multi','FM',sp)-summary('BC','FM',sp)
        g=v-(summary('Multi','Teacher',sp)-summary('BC','Teacher',sp))
        lines+=['',f'Multi FM had higher cumulative Return than BC FM in {wins[i]}/3 seeds. Below are the differences in cumulative Return, mean Cost and episode violation rate (%p).']
        for name,y in [('Multi FM − BC FM',v),('Multi Teacher − BC Teacher',v-g),('Change in Student−Teacher gap',g)]:
            lo,hi=boot(y)
            lines.append('- '+name+'　'+' / '.join(f'{q:+.3f} [{l:+.3f}, {h:+.3f}]' for q,l,h in zip(y.mean((0,1,2)),lo,hi)))
    lines+=['','95% intervals from 2,000 resamples that group all directions of the same map and the three model seeds within an evaluation seed. Variation across training seeds is not included. Because the Student and Teacher visit different states, no causal effect of estimation is claimed from the gap change alone.','',
            '### Local W&B','',
            'In the E47 · Behavior rollout group, pick Teacher, Exact, Point, Gaussian, FM with config.estimator and group by config.representation. Set ID/episode and OOD/episode as the x-axis respectively. The y-axes cumulative_return, mean_cost, cumulative_violation take the prefix of each split.']
    print('verdict',verdict,'wins',wins,d)
    report('E47',lines,verdict,[raw(*k) for k in KEYS],jobs47)
if __name__=='__main__':main()
