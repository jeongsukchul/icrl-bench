"""E48 paired outcomes using all model seeds and holding map clusters together."""
from e48_report import *
from results import csvout
from shape_publish import report

@lru_cache(None)
def summary(m,sp):
    p={k:np.stack([values(m,s,sp)[k] for s in SEEDS]) for k in ('return','cost','violation')}
    return np.stack([p['return'].sum(-1),p['cost'].mean(-1),p['violation'].mean(-1)],-1)
def prefix(m,sp):
    return {k:np.mean([curve(m,s,sp)[k] for s in SEEDS],0) for k in curve(m,42,sp)}
def boot(v):
    d=v.mean((0,2)).reshape(5,32,3)
    ix=np.random.default_rng(2026124849).integers(0,32,(2000,5,32))
    return np.quantile(d[np.arange(5)[None,:,None],ix].mean((1,2)),[.025,.975],axis=0)
def fmt(x):
    return f'{x[0]:.3f} / {x[1]:.3f} / {x[2]:.2f}%'
def episode_tables():
    lines=['# E48 · Full 20-episode adaptation curves','',
           'Mean of model seeds 42–44. Evaluation seeds 2026124801–05. 160 maps × 4 directions per split. Candidate set kept across episodes. An episode is a violation if Cost exceeds the initial budget. Cumulative violation is the fraction of violations among episodes completed up to k. Discovered is the fraction of tasks reached at least once, and confirmed is the fraction of tasks with a single remaining candidate. All fractions are in %.']
    rawrows,agg=[],[]
    for sp in SPLITS:
        lines+=['',f'## {sp}']
        for m in MODES:
            lines+=['',f'### {sp} · {m}','','|k|Return|Cost|Violation|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation|Discovered|Confirmed at start|Confirmed at end|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            d=prefix(m,sp)
            for i in range(20):
                row=dict(split=sp,method=m,episode=i+1,**{k:v[i] for k,v in d.items()})
                agg.append(row)
                lines.append(f'|{i+1}|'+''.join(f'{row[k]:.4f}|' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','known_start','resolved')))
            for s in SEEDS:
                u=curve(m,s,sp)
                for i in range(20):
                    rawrows.append(dict(split=sp,method=m,seed=s,episode=i+1,**{k:v[i] for k,v in u.items()}))
    csvout(O/'by_seed.csv',rawrows)
    csvout(O/'episodes.csv',agg)
    (O/'episodes.md').write_text('\n'.join(lines)+'\n')
def prepare():
    total=0
    env=set()
    for g,s in product(GROUPS,SEEDS):
        y,b,key=load(g,s)
        total+=int(y[...,2].sum())
        env.add(key)
    assert len(env)==1
    episode_tables()
    lines=[]
    stats=[]
    for sp in SPLITS:
        lines+=['',f'## {sp}','','|Method|Cumulative Return / mean Cost / violation rate|Seed 42|Seed 43|Seed 44|Confirmed at 5|Confirmed at 20|','|---|---:|---:|---:|---:|---:|---:|']
        for m in MODES:
            individual=summary(m,sp).mean((1,2))
            q=prefix(m,sp)['resolved']
            lines.append(f'|{m}|{fmt(individual.mean(0))}|'+''.join(fmt(y)+'|' for y in individual)+f'{q[4]:.2f}%|{q[19]:.2f}%|')
        lines+=['','### Each method minus FM, with 95% map-resampling intervals','','|Method|Cumulative Return|Mean Cost|Violation rate %p|Seeds with more reaches|','|---|---:|---:|---:|---:|']
        for m in MODES:
            if m=='FM':continue
            delta=summary(m,sp)-summary('FM',sp)
            l,h=boot(delta)
            mean=delta.mean((0,1,2))
            win=int((delta.mean((1,2))[:,0]>0).sum())
            lines.append(f'|{m}|'+''.join(f'{v:+.3f} [{a:+.3f}, {b:+.3f}]|' for v,a,b in zip(mean,l,h))+f'{win}/3|')
            for i,metric in enumerate(['cumulative_return','mean_cost','cumulative_violation_pp']):
                stats.append(dict(split=sp,method=m,reference='FM',metric=metric,delta=mean[i],low=l[i],high=h[i]))
    csvout(O/'contrasts.csv',stats)
    d=np.stack([(summary('Switch',sp)-summary('FM',sp)).mean((1,2)) for sp in SPLITS])
    v=d.mean(1)
    safe=(v[:,1]<=.5).all() and (v[:,2]<=1.).all()
    wins=(d[1,:,0]>0).sum()
    candidate=safe and v[1,0]>=.5 and v[0,0]>=-.25 and wins>=2
    verdict='candidate for follow-up validation' if candidate else 'current switching scheme rejected' if v[1,0]<=0 or not safe else 'inconclusive'
    intro=['# E48 · Controlling the spread of Flow Matching samples','',
           f'**The primary verdict for switching to Point after confirmation is {verdict}**. The 20-episode cumulative Return difference of Switch−FM is ID {v[0,0]:+.3f}, OOD {v[1,0]:+.3f}, with improvement in {wins}/3 seeds on OOD. Required: OOD +0.5 or more, ID −0.25 or more, improvement in two or more seeds on OOD, and per split a mean Cost increase ≤0.5 and violation rate increase ≤1%p. It is rejected if there is no OOD improvement or the safety limit is exceeded. The other methods are exploratory comparisons.',
           '','[All episodes](E48/episodes.md) · [Tables and figure](E48/curves.png) · [Per-seed results](E48/by_seed.csv) · [Paired differences](E48/contrasts.csv) · [Sample diagnostics](E48/diagnostics.md) · [Raw data](../raw/)','',
           'Controlled DarkPoint. Models 42·43·44, evaluation seeds 2026124801–05. 160 maps and four directions per split, 640 tasks. ID goal absolute value 0.55–0.88, OOD 0.94–1.16. K=20, H=75, at most 5 physics steps per control. The pose and budget are restored every episode and the direction set admitted by the observations is kept. The 8 hazards and goal absolute values are public. Every cell is the 20-episode cumulative reach count / per-episode mean hazard-contact physics steps / fraction of episodes over the original budget. Intervals come from 2,000 resamples grouping the 4 signs per map and the three models within an evaluation seed. Variation from other training seeds is not reflected.',
           '',f'Uses the frozen original PPO-Lag Teacher with Point and FM. {total:,} evaluation control steps, new policy transitions 0. The estimator uses one sample per episode and per candidate change, and FM integrates with Euler 16. The sample mean was not used. Scale and Residual were trained sequentially per model on 1,024 ID maps and 256 validation maps. 1,600 updates each, batch 256, last weights.',
           '', 'Teacher is the actual map, and Exact is a uniform sample among the currently possible maps. FMRepeat changes only the sampling random numbers. With k completed episodes and n remaining hypotheses, Exp multiplies the input noise by 2^(−k/5), InvSqrt by (1+k/5)^(−1/2), and Count by √((n−1)/3). When there is already a single candidate at the episode start, Switch switches to Point, Recode to re-encoding the unique candidate, and Zero to zero noise. Learned multiplies the existing FM input noise by min(1,s). Residual uses Point + s × residual FM in standardized coordinates. s is a positive scalar predicted per input.']
    lines+=['','## W&B','', 'In the local E48 · FM contraction group, select job_type=eval and group by config.method. Use ID/episode and OOD/episode as the x-axis. The y-axes are cumulative_return, mean_cost, cumulative_violation of each split. For job_type=train, look at train/loss and validation/loss against updates.']
    report('E48',intro+lines,verdict,[raw(g,s) for g,s in product(GROUPS,SEEDS)],jobs48)
    import json
    f=O/'check.json'
    info=json.loads(f.read_text())
    info['training_files']={fitted(s).name:sha(fitted(s)) for s in SEEDS}
    f.write_text(json.dumps(info,indent=2))
if __name__=='__main__':prepare()
