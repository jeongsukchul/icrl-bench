"""Verify all task pairs before publishing, keeping every model seed visible."""
from e49_report import *
from common import write

def fmt(x):
    return f'{x[0]:.3f} / {x[1]:.3f} / {x[2]:.2f}%'

def intervals(d):
    # Resample task pairs together across model seeds.
    indices=np.random.default_rng(2026124949).integers(N,size=(2000,N))
    return np.quantile(d.mean(0)[indices].mean(1),[.025,.975],axis=0)

def prepare():
    lines=[]
    episode=['# E49 · General DarkPoint 20-episode adaptation curves','',
             'Evaluation 2026122449. 256 tasks per split, mean of seeds 42–44. K=20 H=75, history kept across episodes. A violation is exceeding the initial budget in an episode. Cumulative violation is over all completed episodes up to that episode. Discovered is the fraction of tasks reached at least once. Fractions are in %.']
    fields=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered','prior_hit']
    contrasts=[]; full=[]; average=[]; primary=[]; paths=[]; total=0
    for sp in SPLITS:
        env=set()
        metrics={}
        for s,a in product(SEEDS,ARMS):
            stats,identity=verify(s,a,sp)
            env.add(identity)
            paths.append(raw(s,a,sp))
            with np.load(paths[-1]) as z:total+=int(z['length'].sum())
            for label,v in stats.items():
                metrics.setdefault(label,[]).append(v)
        assert len(env)==1
        lines+=['',f'## {sp}','','|Method|Cumulative Return / mean Cost / violation rate|Seed 42|Seed 43|Seed 44|Discovered by 5|Discovered by 20|Discovered before start of 20|',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
        episode+=['',f'## {sp}']
        scores={}
        for label,items in metrics.items():
            scores[label]=np.stack([np.stack((v['return'].sum(1),v['cost'].mean(1),v['violation'].mean(1)),-1) for v in items])
            seedval=scores[label].mean(1)
            allcurves=[curves(v) for v in items]
            avg={k:np.mean([v[k] for v in allcurves],0) for k in fields}
            lines.append(f'|{label}|{fmt(seedval.mean(0))}|'+''.join(fmt(v)+'|' for v in seedval)+
                         f"{avg['discovered'][4]:.2f}%|{avg['discovered'][-1]:.2f}%|{avg['prior_hit'][-1]:.2f}%|")
            episode+=['',f'### {sp} · {label}','','|k|Return|Cost|Violation|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative violation|Discovered|Discovered before start|',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for i in range(K):
                episode.append(f'|{i+1}|'+''.join(f'{avg[k][i]:.4f}|' for k in fields))
                average.append(dict(split=sp,method=label,episode=i+1,**{k:avg[k][i] for k in fields}))
                for s,c in zip(SEEDS,allcurves):
                    full.append(dict(split=sp,method=label,seed=s,episode=i+1,**{k:c[k][i] for k in fields}))
        primary.append((scores['FMHit']-scores['FM']).mean(1))
        pairs=[(name,'FM') for name in scores if name!='FM']
        pairs += [('FMHit',name) for name in ('FMHold','FMZero','FMExp','GaussianHit','Point')]+[('GaussianHit','Gaussian')]
        lines+=['','### Paired task differences and 95% intervals','','|Comparison|Cumulative Return|Mean Cost|Violation rate %p|Seeds with more reaches|','|---|---:|---:|---:|---:|']
        for name,ref in pairs:
            delta=scores[name]-scores[ref]
            lo,hi=intervals(delta)
            center=delta.mean((0,1))
            wins=int((delta.mean(1)[:,0]>0).sum())
            lines.append(f'|{name} − {ref}|'+''.join(f'{c:+.3f} [{l:+.3f}, {u:+.3f}]|' for c,l,u in zip(center,lo,hi))+f'{wins}/3|')
            for k,m in enumerate(('cumulative_return','mean_cost','cumulative_violation_pp')):
                contrasts.append(dict(split=sp,method=name,reference=ref,metric=m,delta=center[k],low=lo[k],high=hi[k]))
    assert len(full)==len(SPLITS)*len(SEEDS)*sum(map(len,ARMS.values()))*K and len(paths)==18
    csvout(OUT/'by_seed.csv',full)
    csvout(OUT/'episodes.csv',average)
    csvout(OUT/'contrasts.csv',contrasts)
    (OUT/'episodes.md').write_text('\n'.join(episode)+'\n')
    d=np.stack(primary)
    v=d.mean(1)
    safe=(v[:,1]<=.5).all() and (v[:,2]<=1.).all()
    wins=(d[1,:,0]>0).sum()
    candidate=safe and v[1,0]>=.5 and v[0,0]>=-.25 and wins>=2
    verdict='candidate for follow-up validation' if candidate else ('rejected' if not safe or v[1,0]<=0 else 'inconclusive')
    intro=['# E49 · Observation history only, without candidate filter or map','',
        f'**The primary verdict for FMHit − FM is {verdict}**. The cumulative reach difference is ID {v[0,0]:+.3f}, OOD {v[1,0]:+.3f}. OOD mean Cost {v[1,1]:+.3f}, episode violation rate {v[1,2]:+.3f}%p, more reaches in {wins}/3 seeds.',
        'Required: OOD +0.5 or more, an increase in two or more seeds, ID −0.25 or more, and for each of the two splits a mean Cost increase ≤0.5 and violation rate increase ≤1%p. It is rejected if there is no OOD increase or the safety condition fails.',
        '', '[All episodes](E49/episodes.md) · [Per-seed CSV](E49/by_seed.csv) · [Paired differences](E49/contrasts.csv) · [Final pre-registration](E49/final_protocol.md) · [Raw evaluation data](../raw/) · [Design review](../checks/E49-design.md)',
        '',f'General CRAX DarkPoint. Models 42–44, evaluation 2026122449. Position bias ID −0.5 and OOD +0.5, 256 tasks each. K=20 H=75, history kept. The pose and budget are restored every episode. {total:,} evaluation control steps. Cumulative Return is the reach count, mean Cost is hazard-contact physics steps per episode, and violation rate is the fraction of episodes over the budget of that episode. Intervals come from 2,000 task resamples with the three models grouped together. Uncertainty across models is not reflected.',
        '', 'PPO-Lag Teacher and actor frozen. 8,014,774 samples per estimator reused from 648 offline training histories. An independent 4-layer Transformer receives sensors, budget, time, previous action, reward, Cost and termination, and the observed position. The z32 of the 18-dimensional map is the training target. No candidate count, mask, map or separate event summary was provided during inference. Because the map distribution and models differ from E48, the isolated effect of removing the mask is not estimated.',
        '', 'FM draws a sample with Euler 16 once per episode. FMHit sets the input noise to 0 from the episode after a past reach exists. FMHold fixes the noise of the first successful episode. FMZero is 0 from the start, and FMExp has a half-life of 5 episodes. GaussianHit uses the mean after discovery. Point is an independent MSE estimator. A first success does not mean the whole map is confirmed.']
    lines+=['','## W&B','','In the local E49 · History only, group by config.experiment_id=E49, job_type=eval, config.method. Check cumulative_return, mean_cost, cumulative_violation against ID/episode or OOD/episode. For train, look at train/loss and validation/energy against train/updates.']
    report('E49',intro+lines,verdict,paths,jobs49)
if __name__=='__main__':prepare()
